module Main (main) where

import qualified Data.Binary.Get as BG
import qualified Data.ByteString as SBS
import qualified Data.ByteString.Lazy as BS
import qualified Data.Vector.Storable as V
import qualified Data.Vector.Storable.Mutable as MV
import qualified Data.Vector.Unboxed as U
import qualified Foreign as F
import qualified Options.Applicative as OA
import qualified Data.List.NonEmpty as NE
import qualified Data.Map.Strict as Map
import qualified GHC.Foreign as GF
import Control.Concurrent (MVar, forkOn, newEmptyMVar, putMVar, setNumCapabilities, takeMVar)
import Control.Exception (SomeException, throwIO, try)
import Control.Monad.Reader (ReaderT(runReaderT), MonadIO(liftIO), asks)
import Control.Monad.State (evalStateT, StateT, get, put )
import Data.IORef (IORef, atomicModifyIORef', newIORef, readIORef, writeIORef)
import Data.List (sortBy)
import Data.Maybe (fromMaybe)
import Data.Ord (Down(Down), comparing)
import Data.Time.Clock.POSIX (getPOSIXTime)
import System.IO (hFlush, stdout)
import Control.Monad (forM_, forM, replicateM, void, when)
import Data.Bits (shiftL, shiftR, xor, (.&.))
import Data.ByteString (packCStringLen)
import Data.ByteString.Internal (toForeignPtr)
import GHC.Conc (getNumProcessors)
import GHC.Exts (Addr#, Float (F#), FloatX4#, Int (I#), Int#, MutableByteArray#, Ptr (Ptr), RealWorld,
  atomicReadIntArray#, atomicWriteIntArray#, broadcastFloatX4#, casIntArray#, fetchAddIntArray#, indexFloatOffAddr#,
  indexFloatOffAddrAsFloatX4#, newPinnedByteArray#, plusFloatX4#, readFloatOffAddrAsFloatX4#, timesFloatX4#,
  unpackFloatX4#, writeFloatOffAddrAsFloatX4#, (+#))
import GHC.IO (IO (IO))
import GHC.IO.Encoding (getFileSystemEncoding)
import Numeric (readHex)
import Text.Printf (printf)

newtype StepCount = StepCount Int deriving (Show, Eq, Ord, Num)
newtype TokenVector = TokenVector (V.Vector Float) deriving (Show)
type MVectorFloat = MV.MVector (MV.PrimState IO) Float
type Vocabulary = [BS.ByteString]
type VocabularyScores = [Float]
newtype Token = Token F.Int32 deriving (Show, Eq, Ord, Num)
type PromptTokens = [Token]

-- Runtime type alias
type TransformerResult a = ReaderT Runtime (StateT DecoderCache IO) a

data Runtime = Runtime
  { modelConfig :: ModelConfig,
    workerPool :: WorkerPool
  }

data ModelConfig = ModelConfig
  { modelDim :: Int,
    hiddenDim :: Int,
    numLayers :: Int,
    numAttentionHeads :: Int,
    numKeyValueHeads :: Int,
    vocabSize :: Int,
    seqLen :: Int,
    headDimension :: Int,
    decoder :: TransformerDecoderComponent
  }
  deriving (Show)

--------------------------------------------------------------------------------
-- Data Structure and Class
--------------------------------------------------------------------------------

-- Generic data definitions

data Array2D = Array2D
  { items2D :: V.Vector Float,
    nrows :: Int,
    ncols :: Int
  }
  deriving (Show)

data Array3D = Array3D
  { items3D :: V.Vector Float,
    sizeX :: Int,
    sizeY :: Int,
    sizeZ :: Int
  }
  deriving (Show)

class Array2DOps a where
  matrixRow :: Int -> a -> V.Vector Float
  array2DParser :: Int -> Int -> BG.Get a -- rows -> cols -> parser

instance Array2DOps Array2D where
  matrixRow :: Int -> Array2D -> V.Vector Float
  matrixRow i Array2D {items2D, ncols} = V.slice (i * ncols) ncols items2D

  array2DParser :: Int -> Int -> BG.Get Array2D
  array2DParser rows cols = do
    vec <- vectorParser (rows * cols)
    return Array2D {items2D = vec, nrows = rows, ncols = cols}

class Array3DOps a where
  array2DSlice :: Int -> a -> Array2D
  array3DParser :: Int -> Int -> Int -> BG.Get a

instance Array3DOps Array3D where
  array2DSlice :: Int -> Array3D -> Array2D
  array2DSlice k Array3D {items3D, sizeX, sizeY, sizeZ}
    | k < 0 || k >= sizeX = error "array2DSlice: index out of bounds"
    | otherwise =
        Array2D
          { items2D = V.slice (k * sizeY * sizeZ) (sizeY * sizeZ) items3D,
            nrows = sizeY,
            ncols = sizeZ
          }

  array3DParser :: Int -> Int -> Int -> BG.Get Array3D
  array3DParser sx sy sz = do
    let totalSize = sx * sy * sz
    vec <- vectorParser totalSize
    return Array3D {items3D = vec, sizeX = sx, sizeY = sy, sizeZ = sz}

-- The vector shares the memory of the input rather than copying it. The values
-- are used as they are, so this expects a little-endian machine.
vectorParser :: Int -> BG.Get (V.Vector Float)
vectorParser count = do
  (bytes, _, _) <- toForeignPtr <$> BG.getByteString (count * F.sizeOf (0 :: Float))
  return $! V.unsafeFromForeignPtr0 (F.castForeignPtr bytes) count

-- Data definitions for LLM architecture

data EmbeddingComponent = EmbeddingComponent
  { vocabulary :: Array2D,
    rmsFinalWeight :: V.Vector Float,
    classifier :: Array2D -- output weights, often the same as the vocabulary
  } deriving (Show)

data RotaryEncodingComponent = RotaryEncodingComponent
  { freqCos :: Array2D,
    freqSin :: Array2D
  } deriving (Show)

data SingleHeadComponent = SingleHeadComponent
  { wqHead :: Array2D    -- size headDim x modelDim
  , wkHead :: Array2D
  , wvHead :: Array2D
  , rotary :: RotaryEncodingComponent
  } deriving (Show)

data MultiHeadAttentionComponent = MultiHeadAttentionComponent
  { heads    :: [SingleHeadComponent]
  , mWo      :: Array2D         -- Output projection matrix
  , rmsAtt   :: V.Vector Float  -- RMSNorm before QKV projection
  } deriving (Show)

data FeedForwardNetworkComponent = FeedForwardNetworkComponent
  { fW1 :: Array2D,
    fW2 :: Array2D,
    fW3 :: Array2D,
    fRMSFfn :: V.Vector Float
  } deriving (Show)

data TransformerLayerComponent = TransformerLayerComponent
  {
    multiHeadAttention :: MultiHeadAttentionComponent,
    feedforwardNetwork :: FeedForwardNetworkComponent
  } deriving (Show)

data TransformerDecoderComponent = TransformerDecoderComponent
  { modelEmbedding :: EmbeddingComponent,
    modelLayers :: [TransformerLayerComponent]
  } deriving (Show)

data HeadCache = HeadCache
  { headKeyCache   :: MVectorFloat  -- Size: seqLen * headDim
  , headValueCache :: MVectorFloat  -- Size: seqLen * headDim
  }

newtype LayerAttentionCache = LayerAttentionCache
  { multiHeadCache :: [HeadCache]
  }

newtype DecoderCache = DecoderCache
  { layerCache :: [LayerAttentionCache]
  }

--------------------------------------------------------------------------------
-- Main entry point
--------------------------------------------------------------------------------

main :: IO ()
main = do
  Options {seed, tokenizerFile, modelFile, temperature, topP, steps,
         threads, prompt} <- OA.execParser $ OA.info (optionsParser OA.<**> OA.helper) OA.fullDesc
  -- Read strictly, as a single block that the weights can share
  modelFileContent <- BS.fromStrict <$> SBS.readFile modelFile
  tokenizerFileContent <- BS.readFile tokenizerFile
  modelRunner modelFileContent tokenizerFileContent (Sampler (realToFrac temperature) (realToFrac topP)) steps threads prompt seed

--------------------------------------------------------------------------------
-- Options
--------------------------------------------------------------------------------

data Options = Options
  { seed :: Maybe Int,
    tokenizerFile :: FilePath,
    modelFile :: FilePath,
    temperature :: Double,
    topP :: Double,
    steps :: Int,
    threads :: Maybe Int,
    prompt :: Maybe String
  }

-- Parser for command-line options
optionsParser :: OA.Parser Options
optionsParser =
  Options
    <$> OA.optional (OA.option OA.auto (OA.long "seed" <> OA.help "Positive seed, for reproducible output (default: current time)"))
    <*> OA.strOption (OA.long "tokenizer-file" <> OA.value "./data/tokenizer.bin" <> OA.help "Tokenizer binary file")
    <*> OA.strOption (OA.long "model-file" <> OA.value "./data/stories15M.bin" <> OA.metavar "MODEL_FILE" <> OA.help "Model binary file")
    <*> OA.option OA.auto (OA.long "temperature" <> OA.value 0.0 <> OA.metavar "TEMPERATURE" <> OA.help "Temperature")
    <*> OA.option OA.auto (OA.long "top-p" <> OA.value 0.9 <> OA.metavar "TOP_P" <> OA.help "Sample among the likeliest tokens that add up to this probability (default: 0.9, 1 to disable)")
    <*> OA.option OA.auto (OA.long "steps" <> OA.value 256 <> OA.metavar "STEPS" <> OA.help "Number of steps, limited to what the model supports (default: 256, 0 for the maximum)")
    <*> OA.optional (OA.option OA.auto (OA.long "threads" <> OA.metavar "THREADS" <> OA.help "Number of threads (default: half the logical processors, at most 8)"))
    <*> OA.optional (OA.strArgument (OA.metavar "PROMPT" <> OA.help "Initial prompt"))

--------------------------------------------------------------------------------
-- Binary Parsing
--------------------------------------------------------------------------------
modelConfigParser :: BG.Get ModelConfig
modelConfigParser = do
  modelDim <- fromIntegral <$> BG.getInt32le
  hiddenDim <- fromIntegral <$> BG.getInt32le
  numLayers <- fromIntegral <$> BG.getInt32le
  numAttentionHeads <- fromIntegral <$> BG.getInt32le
  numKeyValueHeads <- fromIntegral <$> BG.getInt32le
  -- A negative vocabulary size means that the model has its own classifier weights
  signedVocabSize <- fromIntegral <$> BG.getInt32le
  let vocabSize = abs signedVocabSize
  seqLen <- fromIntegral <$> BG.getInt32le
  vocabulary <- array2DParser vocabSize modelDim
  rmsAttWeight <- array2DParser numLayers modelDim :: BG.Get Array2D
  wq <- array3DParser numLayers modelDim modelDim :: BG.Get Array3D
  wk <- array3DParser numLayers (numKeyValueHeads * (modelDim `div` numAttentionHeads)) modelDim :: BG.Get Array3D
  wv <- array3DParser numLayers (numKeyValueHeads * (modelDim `div` numAttentionHeads)) modelDim :: BG.Get Array3D
  wo <- array3DParser numLayers modelDim modelDim :: BG.Get Array3D
  rmsFfnWeight' <- array2DParser numLayers modelDim :: BG.Get Array2D
  w1 <- array3DParser numLayers hiddenDim modelDim :: BG.Get Array3D
  w2 <- array3DParser numLayers modelDim hiddenDim :: BG.Get Array3D
  w3 <- array3DParser numLayers hiddenDim modelDim :: BG.Get Array3D
  rmsFinalWeight <- vectorParser modelDim
  freqCos <- array2DParser seqLen ((modelDim `div` numAttentionHeads) `div` 2)
  freqSin <- array2DParser seqLen ((modelDim `div` numAttentionHeads) `div` 2)
  classifier <- if signedVocabSize < 0 then array2DParser vocabSize modelDim else return vocabulary

  let
      headDimension = modelDim `div` numAttentionHeads
      -- Several attention heads may share the same key/value head
      keyValueHead headIdx = headIdx `div` (numAttentionHeads `div` numKeyValueHeads)
      -- Construct the Embedding
      modelEmbedding = EmbeddingComponent { vocabulary, rmsFinalWeight, classifier }
      -- Construct the parameters for Transformer layers
      modelLayers =
        [ TransformerLayerComponent {
          multiHeadAttention = MultiHeadAttentionComponent
                { heads = [ SingleHeadComponent
                              { wqHead = headArray2D layerIdx headIdx headDimension wq
                              , wkHead = headArray2D layerIdx (keyValueHead headIdx) headDimension wk
                              , wvHead = headArray2D layerIdx (keyValueHead headIdx) headDimension wv
                              , rotary = RotaryEncodingComponent { freqCos, freqSin }
                              }
                          | headIdx <- [0..numAttentionHeads - 1]
                          ]
                , mWo     = array2DSlice layerIdx wo
                , rmsAtt = matrixRow layerIdx rmsAttWeight
                },
            feedforwardNetwork = FeedForwardNetworkComponent
                     { fW1 = array2DSlice layerIdx w1,
                       fW2 = array2DSlice layerIdx w2,
                       fW3 = array2DSlice layerIdx w3,
                       fRMSFfn = matrixRow layerIdx rmsFfnWeight'
                     }
            }
        | layerIdx <- [0..numLayers - 1]
        ]
      -- Construct the TransformerArchitecture
      decoder = TransformerDecoderComponent { modelEmbedding, modelLayers }
  return $ ModelConfig {modelDim, hiddenDim, numLayers, numAttentionHeads,
    numKeyValueHeads, vocabSize, seqLen, headDimension, decoder}

headArray2D :: Int      -- ^ layer index
               -> Int      -- ^ head index
               -> Int      -- ^ headDim (rows per head)
               -> Array3D  -- ^ the big 3D tensor (layers × rows × cols)
               -> Array2D  -- ^ the resulting (headDim × ncols) matrix
headArray2D layerIdx headIdx headDim (Array3D vec _ sizeY sizeZ) =
  let
    -- sizeY is the total number of rows = numHeads * headDim
    ncols    = sizeZ
    startRow = headIdx * headDim
    -- Offset to this layer’s slice:
    layerOffset = layerIdx * sizeY * sizeZ
    -- Rows of a head are contiguous, so this shares the original storage
    newItems = V.slice (layerOffset + startRow * ncols) (headDim * ncols) vec
  in Array2D { items2D = newItems, nrows = headDim, ncols = ncols }

newDecoderCache :: ModelConfig -> IO DecoderCache
newDecoderCache ModelConfig{numLayers, numAttentionHeads, seqLen, headDimension} = do
  let cacheSize = seqLen * headDimension
  layerCachesList <- replicateM numLayers $ do
    headCachesList <- replicateM numAttentionHeads $ do
      kc <- MV.new cacheSize
      vc <- MV.new cacheSize
      return $ HeadCache { headKeyCache = kc, headValueCache = vc }
    return $ LayerAttentionCache { multiHeadCache = headCachesList }
  return $ DecoderCache { layerCache = layerCachesList }

--------------------------------------------------------------------------------
-- Tokenizer
--------------------------------------------------------------------------------

scoredVocabulary :: BS.ByteString -> Int -> (Vocabulary, VocabularyScores)
scoredVocabulary fileContent size = (vocab, vocabScores)
  where
    scoresTokens = BG.runGet scoredTokensParser fileContent
    vocabScores = map fst scoresTokens
    vocab = map snd scoresTokens

    scoredTokensParser :: BG.Get [(Float, BS.ByteString)]
    scoredTokensParser = replicateM size scoredTokenParser

    scoredTokenParser :: BG.Get (Float, BS.ByteString)
    scoredTokenParser = do
      score <- BG.getFloatle
      tokenSize <- BG.getInt32le
      token <- BG.getLazyByteString (fromIntegral tokenSize)
      return (score, token)

promptTokenizer :: BS.ByteString -> Int -> BS.ByteString -> (PromptTokens, Vocabulary)
promptTokenizer file size prompt = (bpeEncoder prompt vocab vocabScores, vocab)
  where
    (vocab, vocabScores) = scoredVocabulary (BS.drop 4 file) size

type VocabularyIndex = Map.Map BS.ByteString Int

-- Keeps the first index when a token appears several times
vocabularyIndex :: Vocabulary -> VocabularyIndex
vocabularyIndex vocab = Map.fromListWith min (zip vocab [0 ..])

vocabularyPosition :: BS.ByteString -> VocabularyIndex -> Int
vocabularyPosition = Map.findWithDefault (-1)

bpeMerger :: VocabularyIndex -> [Token] -> Vocabulary -> VocabularyScores -> PromptTokens
bpeMerger vocabIndex tokens vocab vocabScores = case bestPair tokens of
  Just (bestIndex, bestToken) ->
    bpeMerger vocabIndex (pairMerger bestIndex bestToken tokens) vocab vocabScores
  Nothing ->
    tokens
  where
    -- The mergeable pair with the highest score, the leftmost one on ties
    bestPair :: [Token] -> Maybe (Int, Token)
    bestPair tokens' = bestCandidate <$> NE.nonEmpty candidates
      where
        candidates =
          [ (vocabScores !! pos, (count, fromIntegral pos))
          | (count, Token tokenPrev, Token tokenNext) <- zip3 [0 ..] tokens' (drop 1 tokens'),
            let pos = vocabularyPosition ((vocab !! fromIntegral tokenPrev) `BS.append` (vocab !! fromIntegral tokenNext)) vocabIndex,
            pos /= -1
          ]
        bestCandidate = snd . foldl1 (\best next -> if fst next > fst best then next else best)

    pairMerger :: Int -> Token -> [Token] -> [Token]
    pairMerger count token tokens' =
      take count tokens' ++ [token] ++ drop (count + 2) tokens'

-- Encodes the prompt, after a leading space like the reference tokenizer
bpeEncoder :: BS.ByteString -> Vocabulary -> VocabularyScores -> PromptTokens
bpeEncoder prompt vocab vocabScores
  | BS.null prompt = []
  | otherwise = bpeMerger vocabIndex (concatMap characterEncoder (" " : utf8Characters prompt)) vocab vocabScores
  where
    vocabIndex = vocabularyIndex vocab
    -- Characters missing from the vocabulary are encoded byte by byte: the
    -- byte tokens come right after <unk>, <s> and </s>
    characterEncoder character = case Map.lookup character vocabIndex of
      Just idx -> [fromIntegral idx]
      Nothing -> [fromIntegral byte + 3 | byte <- BS.unpack character]

-- Splits after each complete UTF-8 character (at most 4 bytes)
utf8Characters :: BS.ByteString -> [BS.ByteString]
utf8Characters bytes
  | BS.null bytes = []
  | otherwise = character : utf8Characters rest
  where
    continuationByte byte = byte .&. 0xC0 == 0x80
    continuation = BS.takeWhile continuationByte (BS.take 3 (BS.drop 1 bytes))
    (character, rest) = BS.splitAt (1 + BS.length continuation) bytes

-- Text to print for a token, given the previous one
tokenDecoder :: Vocabulary -> Token -> Token -> BS.ByteString
tokenDecoder vocab previous (Token token) = case rawByte piece of
  Just byte
    | controlByte byte -> ""
    | otherwise -> BS.singleton byte
  Nothing -> piece
  where
    word = vocab !! fromIntegral token
    -- The space added in front of the text is not part of it
    piece
      | previous == 1 = fromMaybe word (BS.stripPrefix " " word)
      | otherwise = word
    controlByte byte = (byte < 0x20 && (byte < 0x09 || byte > 0x0D)) || byte == 0x7F

-- Some tokens stand for a single byte and are spelled like <0x0A>
rawByte :: BS.ByteString -> Maybe F.Word8
rawByte piece = do
  digits <- BS.stripPrefix "<0x" piece >>= BS.stripSuffix ">"
  case readHex (map (toEnum . fromEnum) (BS.unpack digits)) of
    [(byte, "")] | BS.length digits == 2 -> Just byte
    _ -> Nothing

--------------------------------------------------------------------------------
-- Parallelism
--------------------------------------------------------------------------------

-- Threads kept alive for the whole run. They share out the work through atomic
-- counters, and keep checking them for a moment before going to sleep: the jobs
-- are so short that waking threads up would take a good part of the time.
data WorkerPool = WorkerPool
  { poolSize :: Int, -- including the calling thread
    poolJob :: IORef Job,
    poolFailure :: IORef (Maybe SomeException), -- the first one of the current job
    jobNumber :: Counter, -- a new number tells the workers to start
    nextIndex :: Counter,
    busyWorkers :: Counter,
    spinLimit :: Int, -- checks of a counter before going to sleep
    callerAlarm :: Alarm,
    workerAlarms :: [Alarm]
  }

-- An action to run for every index in [0, count)
data Job = Job Int (Int -> IO ())

newWorkerPool :: Int -> IO WorkerPool
newWorkerPool size = do
  setNumCapabilities size
  processors <- getNumProcessors
  poolJob <- newIORef (Job 0 (const (return ())))
  poolFailure <- newIORef Nothing
  jobNumber <- newCounter
  nextIndex <- newCounter
  busyWorkers <- newCounter
  callerAlarm <- newAlarm
  workerAlarms <- replicateM (size - 1) newAlarm
  let -- With more threads than processors, waiting threads must get out of the way
      spinLimit = if size <= processors then 100_000 else 1_000
      pool = WorkerPool {poolSize = size, ..}
      worker alarm previous = do
        number <- spinBarrier spinLimit alarm jobNumber (/= previous)
        jobShare pool
        busy <- counterAddition busyWorkers (-1)
        when (busy == 1) $ alarmSignal callerAlarm
        worker alarm number
  forM_ (zip [1 ..] workerAlarms) $ \(i, alarm) -> forkOn i (worker alarm 0)
  return pool

-- Runs the action for every index in [0, count), returning once all are done.
-- Must not be nested. The first failure, if any, is rethrown in the caller.
parallelLoop :: WorkerPool -> Int -> (Int -> IO ()) -> IO ()
parallelLoop pool@WorkerPool {poolSize, poolJob, poolFailure, jobNumber, nextIndex, busyWorkers, spinLimit, callerAlarm, workerAlarms} count action = do
  writeIORef poolJob (Job count action)
  counterReset nextIndex 0
  counterReset busyWorkers (poolSize - 1)
  void $ counterAddition jobNumber 1
  mapM_ alarmSignal workerAlarms
  jobShare pool
  void $ spinBarrier spinLimit callerAlarm busyWorkers (== 0)
  failure <- readIORef poolFailure
  forM_ failure $ \exception -> writeIORef poolFailure Nothing >> throwIO exception

-- One thread's part of the current job: takes the next index until none is left
jobShare :: WorkerPool -> IO ()
jobShare WorkerPool {poolJob, poolFailure, nextIndex} = do
  Job count action <- readIORef poolJob
  let loop = do
        i <- counterAddition nextIndex 1
        when (i < count) $ action i >> loop
  outcome <- try loop
  case outcome of
    Right () -> return ()
    Left exception -> atomicModifyIORef' poolFailure $ \first -> (Just (fromMaybe exception first), ())

-- Waits until the counter meets the condition, and returns its value. Going to
-- sleep after a while matters when there are fewer free processors than threads:
-- a waiting thread would otherwise hold up the ones that still have work to do.
spinBarrier :: Int -> Alarm -> Counter -> (Int -> Bool) -> IO Int
spinBarrier spinLimit Alarm {sleeper, bell} counter condition = loop spinLimit
  where
    loop !spins = do
      value <- counterValue counter
      if condition value then return value
        else if spins > 0 then loop (spins - 1)
        else do
          counterReset sleeper 1
          -- The counter may have changed just before the alarm was set
          latest <- counterValue counter
          signalled <- if condition latest then (== 0) <$> counterExchange sleeper 0 else return True
          when signalled $ takeMVar bell
          loop spinLimit
{-# INLINE spinBarrier #-}

-- Wakes up one particular thread, if it is asleep
data Alarm = Alarm
  { sleeper :: Counter, -- 1 when the thread is asleep, or about to be
    bell :: MVar ()
  }

newAlarm :: IO Alarm
newAlarm = Alarm <$> newCounter <*> newEmptyMVar

-- To be used after changing the counter that the thread is waiting for
alarmSignal :: Alarm -> IO ()
alarmSignal Alarm {sleeper, bell} = do
  asleep <- counterValue sleeper
  when (asleep == 1) $ do
    before <- counterExchange sleeper 0
    when (before == 1) $ putMVar bell ()

-- An integer that several threads can change at the same time
data Counter = Counter (MutableByteArray# RealWorld)

-- Takes 256 bytes and uses the middle, so that no other data shares its cache line
newCounter :: IO Counter
newCounter = do
  counter <- IO $ \s0 -> case newPinnedByteArray# 256# s0 of
    (# s1, array #) -> (# s1, Counter array #)
  counterReset counter 0
  return counter

counterValue :: Counter -> IO Int
counterValue (Counter array) = IO $ \s0 -> case atomicReadIntArray# array 16# s0 of
  (# s1, value #) -> (# s1, I# value #)

counterReset :: Counter -> Int -> IO ()
counterReset (Counter array) (I# value) = IO $ \s0 -> case atomicWriteIntArray# array 16# value s0 of
  s1 -> (# s1, () #)

-- Sets a new value and returns the one from before
counterExchange :: Counter -> Int -> IO Int
counterExchange counter value = do
  before <- counterValue counter
  swapped <- counterSwap counter before value
  if swapped then return before else counterExchange counter value

-- Sets the new value only if the counter still has the expected one
counterSwap :: Counter -> Int -> Int -> IO Bool
counterSwap (Counter array) (I# expected) (I# value) = IO $ \s0 -> case casIntArray# array 16# expected value s0 of
  (# s1, before #) -> (# s1, I# before == I# expected #)

-- Returns the value from before the addition
counterAddition :: Counter -> Int -> IO Int
counterAddition (Counter array) (I# amount) = IO $ \s0 -> case fetchAddIntArray# array 16# amount s0 of
  (# s1, value #) -> (# s1, I# value #)

parallelTraversal :: [a] -> (a -> IO b) -> TransformerResult [b]
parallelTraversal items action = do
  pool <- asks workerPool
  liftIO $ do
    slots <- forM items $ \item -> do
      slot <- newEmptyMVar
      return (item, slot)
    let jobs = Map.fromDistinctAscList (zip [0 ..] slots)
    parallelLoop pool (length slots) $ \i -> do
      let (item, slot) = jobs Map.! i
      result <- action item
      putMVar slot $! result
    mapM (takeMVar . snd) slots

--------------------------------------------------------------------------------
-- SIMD
--------------------------------------------------------------------------------

-- Numeric loops over 4 floats at a time. They need GHC 9.12 or later, whose
-- native code generator supports 128-bit SIMD, which every x86-64 CPU has.
-- Nothing here checks bounds: that is up to the callers.

-- Dot product of two arrays of the given length. There are four running sums
-- of 4 lanes, so that the CPU can overlap the additions rather than wait for
-- the previous one. Reading the arrays in order matters just as much: working
-- on several matrix rows at once halves the speed when they aren't cached.
dotProduct :: Int -> Ptr Float -> Ptr Float -> IO Float
dotProduct !size (Ptr row) (Ptr input) = loop 0 zero zero zero zero
  where
    !zero = broadcastFloatX4# 0.0#
    loop :: Int -> FloatX4# -> FloatX4# -> FloatX4# -> FloatX4# -> IO Float
    loop !i@(I# i#) a b c d
      | i + 16 <= size = loop (i + 16) (laneTotals i# a) (laneTotals (i# +# 4#) b) (laneTotals (i# +# 8#) c) (laneTotals (i# +# 12#) d)
      | otherwise = return $! dotProductRemainder size row input i (laneAdder (plusFloatX4# (plusFloatX4# a b) (plusFloatX4# c d)))
    laneTotals :: Int# -> FloatX4# -> FloatX4#
    laneTotals i total = productAccumulator row i (indexFloatOffAddrAsFloatX4# input i) total
    {-# INLINE laneTotals #-}

-- Adds an array, multiplied by a factor, to the output.
scaledAdder :: Int -> Float -> Ptr Float -> Ptr Float -> IO ()
scaledAdder !size factor@(F# factor#) source@(Ptr source#) out@(Ptr out#) = loop 0
  where
    !factors = broadcastFloatX4# factor#
    loop :: Int -> IO ()
    loop !i@(I# i#)
      | i + 4 <= size = do
          IO $ \s0 -> case readFloatOffAddrAsFloatX4# out# i# s0 of
            (# s1, y #) -> (# writeFloatOffAddrAsFloatX4# out# i# (productAccumulator source# i# factors y) s1, () #)
          loop (i + 4)
      | i < size = do
          x <- F.peekElemOff source i
          y <- F.peekElemOff out i
          F.pokeElemOff out i (y + factor * x)
          loop (i + 1)
      | otherwise = return ()

-- total + row[i .. i + 3] * x
productAccumulator :: Addr# -> Int# -> FloatX4# -> FloatX4# -> FloatX4#
productAccumulator row i x total = plusFloatX4# total (timesFloatX4# (indexFloatOffAddrAsFloatX4# row i) x)
{-# INLINE productAccumulator #-}

laneAdder :: FloatX4# -> Float
laneAdder lanes = case unpackFloatX4# lanes of
  (# w, x, y, z #) -> (F# w + F# x) + (F# y + F# z)
{-# INLINE laneAdder #-}

-- Finishes a dot product from the given index, one element at a time.
dotProductRemainder :: Int -> Addr# -> Addr# -> Int -> Float -> Float
dotProductRemainder !size row input = loop
  where
    loop !i@(I# i#) !total
      | i < size = loop (i + 1) (total + F# (indexFloatOffAddr# row i#) * F# (indexFloatOffAddr# input i#))
      | otherwise = total

--------------------------------------------------------------------------------
-- LLM Structure
--------------------------------------------------------------------------------

-- Writes the products of rows [from, to) with the vector into the output
rowProducts :: Array2D -> V.Vector Float -> MVectorFloat -> Int -> Int -> IO ()
rowProducts (Array2D items rows cols) vec out from to
  | from < 0 || to > rows || rows > MV.length out || cols /= V.length vec || rows * cols > V.length items =
      error "rowProducts: dimension mismatch"
  | otherwise = V.unsafeWith items $ \weights -> V.unsafeWith vec $ \input ->
      forM_ [from .. to - 1] $ \row ->
        dotProduct cols (weights `F.advancePtr` (row * cols)) input >>= MV.unsafeWrite out row

-- Vector multiplication by a Matrix, on the calling thread
matrixVectorProduct :: Array2D -> V.Vector Float -> IO (V.Vector Float)
matrixVectorProduct matrix vec = do
  out <- MV.unsafeNew (nrows matrix)
  rowProducts matrix vec out 0 (nrows matrix)
  V.unsafeFreeze out

-- Vector multiplication by a Matrix, shared between the workers
parallelMatrixVectorProduct :: Array2D -> V.Vector Float -> TransformerResult (V.Vector Float)
parallelMatrixVectorProduct matrix !vec = do
  pool <- asks workerPool
  liftIO $ do
    let rows = nrows matrix
        -- A few chunks per worker evens out the load
        chunk = max 4 (rows `div` (4 * poolSize pool))
        chunks = (rows + chunk - 1) `div` chunk
    out <- MV.unsafeNew rows
    parallelLoop pool chunks $ \i ->
      rowProducts matrix vec out (i * chunk) (min rows ((i + 1) * chunk))
    V.unsafeFreeze out

-- RMS Norm
rmsNorm :: TokenVector -> V.Vector Float -> TokenVector
rmsNorm (TokenVector vector) weights =
  let squareNorm = V.foldl' (\acc v -> acc + v * v) 0.0 vector
      ss = (squareNorm / fromIntegral (V.length vector)) + 1e-5
      normalized = V.map (* (1.0 / sqrt ss)) vector
   in TokenVector $ V.zipWith (*) weights normalized

-- Activation
sigmoidLinearUnit :: Float -> Float
sigmoidLinearUnit x = x / (1.0 + exp (-x))

-- Softmax
softmax :: V.Vector Float -> Int -> V.Vector Float
softmax values size = V.concat [softmaxValues, V.slice size (V.length values - size) values]
  where
    maxVal = V.maximum (V.take size values)
    expValues = V.map (\x -> exp (x - maxVal)) (V.take size values)
    sumExpValues = V.sum expValues
    softmaxValues = V.map (/ sumExpValues) expValues

tokenEmbedding :: EmbeddingComponent -> Token -> TransformerResult TokenVector
tokenEmbedding embedding (Token tokenCode) = do
  let
    vocab = vocabulary embedding
    rowStart = fromIntegral tokenCode * ncols vocab
    tokenVector = TokenVector $ V.slice rowStart (ncols vocab) (items2D vocab)
  return tokenVector

rotaryEncoder :: RotaryEncodingComponent -> StepCount -> TokenVector -> TokenVector
rotaryEncoder (RotaryEncodingComponent freqCos freqSin) (StepCount step) (TokenVector inputVector) =
  TokenVector $ V.imap rotation inputVector
  where
    cosFrequencies = matrixRow step freqCos
    sinFrequencies = matrixRow step freqSin
    -- Elements are (real, imaginary) pairs
    rotation i x
      | even i = x * cosValue - (inputVector V.! (i + 1)) * sinValue
      | otherwise = (inputVector V.! (i - 1)) * sinValue + x * cosValue
      where
        cosValue = cosFrequencies V.! (i `div` 2)
        sinValue = sinFrequencies V.! (i `div` 2)

feedForwardPass :: FeedForwardNetworkComponent -> TokenVector -> TransformerResult (V.Vector Float)
feedForwardPass feedForwardNetwork inputToken = do
  let
    rmsFfnWeights = fRMSFfn feedForwardNetwork
    w1 = fW1 feedForwardNetwork
    w2 = fW2 feedForwardNetwork
    w3 = fW3 feedForwardNetwork
    TokenVector normalizedInput = rmsNorm inputToken rmsFfnWeights
  gateOutput' <- parallelMatrixVectorProduct w1 normalizedInput
  upProjectionOutput' <- parallelMatrixVectorProduct w3 normalizedInput
  let gateOutput = V.map sigmoidLinearUnit gateOutput'
  parallelMatrixVectorProduct w2 $! V.zipWith (*) gateOutput upProjectionOutput'

-- Per-head attention computation
singleHeadAttention :: HeadCache -> TokenVector -> StepCount -> Int -> IO TokenVector
singleHeadAttention (HeadCache kc vc) (TokenVector qHead) (StepCount stepInt) headDim = do
  -- Safe because everything read from the caches is consumed before returning
  kVec <- V.unsafeFreeze kc
  vVec <- V.unsafeFreeze vc
  let scaling = sqrt (fromIntegral headDim :: Float)
      sequenceLength = stepInt + 1
      keys = Array2D {items2D = kVec, nrows = sequenceLength, ncols = headDim}
  rawScores <- matrixVectorProduct keys qHead
  let !headScores = softmax (V.map (/ scaling) rawScores) sequenceLength
  result <- MV.replicate headDim 0.0
  MV.unsafeWith result $ \output ->
    forM_ [0 .. sequenceLength - 1] $ \pos ->
      V.unsafeWith (V.slice (pos * headDim) headDim vVec) $ \value ->
        scaledAdder headDim (headScores V.! pos) value output
  TokenVector <$> V.unsafeFreeze result

-- One head: QKV projections, rotary encoding, cache update and attention
attentionHead :: SingleHeadComponent -> HeadCache -> StepCount -> Int -> TokenVector -> IO TokenVector
attentionHead headComp headCache step headDim (TokenVector normalizedInput) = do
  q <- matrixVectorProduct (wqHead headComp) normalizedInput
  k <- matrixVectorProduct (wkHead headComp) normalizedInput
  v <- matrixVectorProduct (wvHead headComp) normalizedInput
  let rotated = rotaryEncoder (rotary headComp) step . TokenVector
      !q' = rotated q
  cacheUpdater (headKeyCache headCache) step headDim (rotated k)
  cacheUpdater (headValueCache headCache) step headDim (TokenVector v)
  singleHeadAttention headCache q' step headDim

-- Per-head cache update
cacheUpdater :: MVectorFloat -> StepCount -> Int -> TokenVector -> IO ()
cacheUpdater cache (StepCount step) headDim (TokenVector slice) =
  V.copy (MV.slice (step * headDim) headDim cache) slice

transformerLayer :: MultiHeadAttentionComponent -> FeedForwardNetworkComponent -> LayerAttentionCache -> TokenVector -> StepCount -> TransformerResult (TokenVector, LayerAttentionCache)
transformerLayer mha feedForwardNetwork layerCache inputToken step = do
  network <- asks modelConfig
  let rmsWeights = rmsAtt mha
      !normalizedInput = rmsNorm inputToken rmsWeights
      headDim = headDimension network

  headOutputs <- parallelTraversal (zip (heads mha) (multiHeadCache layerCache)) $ \(headComp, headCache) ->
    attentionHead headComp headCache step headDim normalizedInput

  let multiHeadOut = V.concat [vec | TokenVector vec <- headOutputs]
  attentionDelta <- parallelMatrixVectorProduct (mWo mha) multiHeadOut
  let
      TokenVector inputVector = inputToken
      !tokenAfterAttention = V.zipWith (+) inputVector attentionDelta

  -- Apply FFN
  ffnOut <- feedForwardPass feedForwardNetwork (TokenVector tokenAfterAttention)
  let !finalToken = V.zipWith (+) tokenAfterAttention ffnOut

  return (TokenVector finalToken, layerCache)

transformerLayers :: [TransformerLayerComponent] -> [LayerAttentionCache] -> TokenVector -> StepCount -> TransformerResult (TokenVector, [LayerAttentionCache])
transformerLayers [] [] tv _ = return (tv, [])
transformerLayers (layer : restLayers) (layerCaches : restCaches) tv step = do
  let mha = multiHeadAttention layer
      ffn = feedforwardNetwork layer
  (tv', updatedLayerCaches) <- transformerLayer mha ffn layerCaches tv step
  (tv'', restUpdated) <- transformerLayers restLayers restCaches tv' step
  return (tv'', updatedLayerCaches : restUpdated)
transformerLayers (_ : _) [] _ _ = fail "Mismatch: Non-empty layers but empty caches"
transformerLayers [] (_ : _) _ _ = fail "Mismatch: Empty layers but non-empty caches"

-- classifier logits for a given token vector
transformerLogits :: TransformerDecoderComponent -> TokenVector -> TransformerResult TokenVector
transformerLogits dec tokenVector = do
  let
      rmsWeight = rmsFinalWeight (modelEmbedding dec)
      TokenVector tokenWithRms = rmsNorm tokenVector rmsWeight
  TokenVector <$> parallelMatrixVectorProduct (classifier (modelEmbedding dec)) tokenWithRms

--------------------------------------------------------------------------------
-- Transformer runtime
--------------------------------------------------------------------------------

-- Transformer step
transformer :: Token -> StepCount -> TransformerResult TokenVector
transformer inputTokenCode stepCount = do
  network <- asks modelConfig
  decoderCache <- get
  let
    dec = decoder network
    embeddingLayer = modelEmbedding dec
    layers = modelLayers dec
  inputTokenVector <- tokenEmbedding embeddingLayer inputTokenCode
  (outputTokenVector, updatedCache) <- transformerLayers layers (layerCache decoderCache) inputTokenVector stepCount
  put $ DecoderCache { layerCache = updatedCache }
  -- Classifier into logits
  transformerLogits dec outputTokenVector

-- Sampling, with the same algorithms and random numbers as llama2.c
data Sampler = Sampler
  { samplerTemperature :: Float,
    samplerTopP :: Float
  }

newtype RandomState = RandomState F.Word64

-- Random number in [0, 1), from the xorshift* generator
nextRandom :: RandomState -> (Float, RandomState)
nextRandom (RandomState s0) = (fromIntegral (output `shiftR` 8) / 16777216, RandomState s3)
  where
    s1 = s0 `xor` (s0 `shiftR` 12)
    s2 = s1 `xor` (s1 `shiftL` 25)
    s3 = s2 `xor` (s2 `shiftR` 27)
    output = fromIntegral ((s3 * 0x2545F4914F6CDD1D) `shiftR` 32) :: F.Word32

tokenSampler :: Sampler -> RandomState -> V.Vector Float -> (Token, RandomState)
tokenSampler Sampler {samplerTemperature = temperature, samplerTopP = topP} random logits
  | temperature == 0.0 = (fromIntegral (V.maxIndex logits), random)
  | topP <= 0 || topP >= 1 = (fromIntegral (cumulativeIndex coin probabilities), random')
  | otherwise = (nucleusSampler topP coin probabilities, random')
  where
    probabilities = softmax (V.map (/ temperature) logits) (V.length logits)
    (coin, random') = nextRandom random

-- First index where the cumulative weight exceeds the threshold
cumulativeIndex :: Float -> V.Vector Float -> Int
cumulativeIndex threshold weights = min (V.length weights - 1) $
  V.length $ V.takeWhile (<= threshold) $ V.scanl1' (+) weights

-- Samples from the smallest set of tokens whose total probability exceeds topP
nucleusSampler :: Float -> Float -> V.Vector Float -> Token
nucleusSampler topP coin probabilities = fromIntegral $ fst $ sorted U.! cumulativeIndex (coin * total) nucleus
  where
    -- Tokens below the cutoff can't be part of the set, so there is no need to sort them
    cutoff = (1 - topP) / fromIntegral (V.length probabilities - 1)
    sorted = U.fromList $ sortBy (comparing (Down . snd)) $ U.toList $
      U.filter ((>= cutoff) . snd) $ U.indexed $ U.convert probabilities
    weights = U.convert $ U.map snd sorted
    nucleus = V.take (cumulativeIndex topP weights + 1) weights
    total = V.foldl' (+) 0 nucleus

nextTokenGenerator :: StepCount -> PromptTokens -> Sampler -> Token -> RandomState -> TransformerResult (Token, RandomState)
nextTokenGenerator timestep promptTokens sampler tokenCode random = do
  TokenVector logits <- transformer tokenCode timestep
  let StepCount step = timestep
  return $ case drop step promptTokens of
    promptToken : _ -> (promptToken, random)
    [] -> tokenSampler sampler random logits

-- Prints the generated text and returns the number of steps
tokenGenerator :: StepCount -> PromptTokens -> Sampler -> Vocabulary -> RandomState -> TransformerResult StepCount
tokenGenerator maxSteps promptTokens sampler vocab = loop (StepCount 0) 1
  where
    loop timestep token random
      | timestep >= maxSteps || (timestep /= StepCount 0 && token == 1) = return timestep
      | otherwise = do
          (nextToken, random') <- nextTokenGenerator timestep promptTokens sampler token random
          liftIO $ BS.putStr $ tokenDecoder vocab token nextToken
          liftIO $ hFlush stdout
          loop (timestep + StepCount 1) nextToken random'

-- The exact bytes given on the command line, whatever the locale
argumentBytes :: String -> IO BS.ByteString
argumentBytes argument = do
  encoding <- getFileSystemEncoding
  BS.fromStrict <$> GF.withCStringLen encoding argument packCStringLen

modelRunner :: BS.ByteString -> BS.ByteString -> Sampler -> Int -> Maybe Int -> Maybe String -> Maybe Int -> IO ()
modelRunner modelFileContent tokenizerFileContent sampler steps threads prompt seed = do
  processors <- getNumProcessors
  pool <- newWorkerPool $ max 1 $ fromMaybe (min 8 (processors `div` 2)) threads
  currentTime <- getPOSIXTime
  promptBytes <- argumentBytes (fromMaybe "" prompt)
  let
    -- The generator would only produce zeros from a zero seed
    seedValue = case seed of
      Just value | value > 0 -> fromIntegral value
      _ -> round currentTime
    modelConfigReader :: BS.ByteString -> ModelConfig
    modelConfigReader = BG.runGet modelConfigParser
    config = modelConfigReader modelFileContent
    maxSteps = if steps <= 0 then seqLen config else min steps (seqLen config)
    (promptTokens, vocab) = promptTokenizer tokenizerFileContent (vocabSize config) promptBytes
  attentionKV <- newDecoderCache config
  putStrLn "<s>"
  startTime <- getPOSIXTime
  StepCount countTokens <- evalStateT (runReaderT (tokenGenerator (StepCount maxSteps) promptTokens sampler vocab (RandomState seedValue)) (Runtime config pool)) attentionKV
  endTime <- getPOSIXTime
  let duration :: Double
      duration = realToFrac (endTime - startTime)
      tokensPerSec :: Double
      tokensPerSec = fromIntegral countTokens / duration
  printf "\nduration: %.2fs - (%.02f tokens/s)\n" duration tokensPerSec
  return ()
