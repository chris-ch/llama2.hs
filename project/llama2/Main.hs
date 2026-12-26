module Main (main) where

import qualified Data.Binary.Get as BG
import qualified Data.ByteString.Lazy as BS
import qualified Data.Vector.Unboxed as V
import qualified Data.Vector.Unboxed.Mutable as MV
import qualified Foreign as F
import qualified Options.Applicative as OA
import qualified Data.List.NonEmpty as NE
import qualified Data.Map.Strict as Map
import qualified GHC.Foreign as GF
import Control.Concurrent (MVar, forkOn, newEmptyMVar, putMVar, setNumCapabilities, takeMVar)
import Control.Exception (SomeException, throwIO, try)
import Control.Monad.Reader (ReaderT(runReaderT), MonadIO(liftIO), asks)
import Control.Monad.State (evalStateT, StateT, get, put )
import Data.IORef (atomicModifyIORef', newIORef)
import Data.List (sortBy)
import Data.Maybe (fromMaybe)
import Data.Ord (Down(Down), comparing)
import Data.Time.Clock.POSIX (getPOSIXTime)
import System.IO (hFlush, stdout)
import Control.Monad (forM_, forM, forever, replicateM, void, when)
import Data.Bits (shiftL, shiftR, xor, (.&.))
import Data.ByteString (packCStringLen, useAsCString)
import GHC.Conc (getNumProcessors)
import GHC.IO (unsafePerformIO)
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
  getRow :: Int -> a -> V.Vector Float
  readArray2D :: Int -> Int -> BG.Get a -- rows -> cols -> parser

instance Array2DOps Array2D where
  getRow :: Int -> Array2D -> V.Vector Float
  getRow i Array2D {items2D, ncols} = V.slice (i * ncols) ncols items2D

  readArray2D :: Int -> Int -> BG.Get Array2D
  readArray2D rows cols = do
    vec <- readVector (rows * cols)
    return Array2D {items2D = vec, nrows = rows, ncols = cols}

class Array3DOps a where
  getArray2D :: Int -> a -> Array2D
  readArray3D :: Int -> Int -> Int -> BG.Get a

instance Array3DOps Array3D where
  getArray2D :: Int -> Array3D -> Array2D
  getArray2D k Array3D {items3D, sizeX, sizeY, sizeZ}
    | k < 0 || k >= sizeX = error "getArray2D: index out of bounds"
    | otherwise =
        Array2D
          { items2D = V.slice (k * sizeY * sizeZ) (sizeY * sizeZ) items3D,
            nrows = sizeY,
            ncols = sizeZ
          }

  readArray3D :: Int -> Int -> Int -> BG.Get Array3D
  readArray3D sx sy sz = do
    let totalSize = sx * sy * sz
    vec <- readVector totalSize
    return Array3D {items3D = vec, sizeX = sx, sizeY = sy, sizeZ = sz}

readVector :: Int -> BG.Get (V.Vector Float)
readVector count = do
  byteData <- BG.getByteString (count * 4)
  return $! unsafePerformIO $ do
    useAsCString byteData $ \ptr -> do
      let floatPtr = F.castPtr ptr :: F.Ptr Float
      V.generateM count (F.peekElemOff floatPtr)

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
  modelFileContent <- BS.readFile modelFile
  tokenizerFileContent <- BS.readFile tokenizerFile
  runModel modelFileContent tokenizerFileContent (Sampler (realToFrac temperature) (realToFrac topP)) steps threads prompt seed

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
parseModelConfigFile :: BG.Get ModelConfig
parseModelConfigFile = do
  modelDim <- fromIntegral <$> BG.getInt32le
  hiddenDim <- fromIntegral <$> BG.getInt32le
  numLayers <- fromIntegral <$> BG.getInt32le
  numAttentionHeads <- fromIntegral <$> BG.getInt32le
  numKeyValueHeads <- fromIntegral <$> BG.getInt32le
  -- A negative vocabulary size means that the model has its own classifier weights
  signedVocabSize <- fromIntegral <$> BG.getInt32le
  let vocabSize = abs signedVocabSize
  seqLen <- fromIntegral <$> BG.getInt32le
  vocabulary <- readArray2D vocabSize modelDim
  rmsAttWeight <- readArray2D numLayers modelDim :: BG.Get Array2D
  wq <- readArray3D numLayers modelDim modelDim :: BG.Get Array3D
  wk <- readArray3D numLayers (numKeyValueHeads * (modelDim `div` numAttentionHeads)) modelDim :: BG.Get Array3D
  wv <- readArray3D numLayers (numKeyValueHeads * (modelDim `div` numAttentionHeads)) modelDim :: BG.Get Array3D
  wo <- readArray3D numLayers modelDim modelDim :: BG.Get Array3D
  rmsFfnWeight' <- readArray2D numLayers modelDim :: BG.Get Array2D
  w1 <- readArray3D numLayers hiddenDim modelDim :: BG.Get Array3D
  w2 <- readArray3D numLayers modelDim hiddenDim :: BG.Get Array3D
  w3 <- readArray3D numLayers hiddenDim modelDim :: BG.Get Array3D
  rmsFinalWeight <- readVector modelDim
  freqCos <- readArray2D seqLen ((modelDim `div` numAttentionHeads) `div` 2)
  freqSin <- readArray2D seqLen ((modelDim `div` numAttentionHeads) `div` 2)
  classifier <- if signedVocabSize < 0 then readArray2D vocabSize modelDim else return vocabulary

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
                              { wqHead = getHeadArray2D layerIdx headIdx headDimension wq
                              , wkHead = getHeadArray2D layerIdx (keyValueHead headIdx) headDimension wk
                              , wvHead = getHeadArray2D layerIdx (keyValueHead headIdx) headDimension wv
                              , rotary = RotaryEncodingComponent { freqCos, freqSin }
                              }
                          | headIdx <- [0..numAttentionHeads - 1]
                          ]
                , mWo     = getArray2D layerIdx wo
                , rmsAtt = getRow layerIdx rmsAttWeight
                },
            feedforwardNetwork = FeedForwardNetworkComponent
                     { fW1 = getArray2D layerIdx w1,
                       fW2 = getArray2D layerIdx w2,
                       fW3 = getArray2D layerIdx w3,
                       fRMSFfn = getRow layerIdx rmsFfnWeight'
                     }
            }
        | layerIdx <- [0..numLayers - 1]
        ]
      -- Construct the TransformerArchitecture
      decoder = TransformerDecoderComponent { modelEmbedding, modelLayers }
  return $ ModelConfig {modelDim, hiddenDim, numLayers, numAttentionHeads,
    numKeyValueHeads, vocabSize, seqLen, headDimension, decoder}

getHeadArray2D :: Int      -- ^ layer index
               -> Int      -- ^ head index
               -> Int      -- ^ headDim (rows per head)
               -> Array3D  -- ^ the big 3D tensor (layers × rows × cols)
               -> Array2D  -- ^ the resulting (headDim × ncols) matrix
getHeadArray2D layerIdx headIdx headDim (Array3D vec _ sizeY sizeZ) =
  let
    -- sizeY is the total number of rows = numHeads * headDim
    ncols    = sizeZ
    startRow = headIdx * headDim
    -- Offset to this layer’s slice:
    layerOffset = layerIdx * sizeY * sizeZ
    -- Rows of a head are contiguous, so this shares the original storage
    newItems = V.slice (layerOffset + startRow * ncols) (headDim * ncols) vec
  in Array2D { items2D = newItems, nrows = headDim, ncols = ncols }

initDecoderCaches :: ModelConfig -> IO DecoderCache
initDecoderCaches ModelConfig{numLayers, seqLen, headDimension, decoder} = do
  let numHeads = length (heads (multiHeadAttention (head (modelLayers decoder))))
      cacheSize = seqLen * headDimension
  layerCachesList <- replicateM numLayers $ do
    headCachesList <- replicateM numHeads $ do
      kc <- MV.new cacheSize
      vc <- MV.new cacheSize
      return $ HeadCache { headKeyCache = kc, headValueCache = vc }
    return $ LayerAttentionCache { multiHeadCache = headCachesList }
  return $ DecoderCache { layerCache = layerCachesList }

--------------------------------------------------------------------------------
-- Tokenizer
--------------------------------------------------------------------------------

parseTokens :: BS.ByteString -> Int -> (Vocabulary, VocabularyScores)
parseTokens fileContent size = (vocab, vocabScores)
  where
    scoresTokens = BG.runGet scoresAndTokens fileContent
    vocabScores = map fst scoresTokens
    vocab = map snd scoresTokens

    scoresAndTokens :: BG.Get [(Float, BS.ByteString)]
    scoresAndTokens = replicateM size readToken

    readToken :: BG.Get (Float, BS.ByteString)
    readToken = do
      score <- BG.getFloatle
      tokenSize <- BG.getInt32le
      token <- BG.getLazyByteString (fromIntegral tokenSize)
      return (score, token)

tokenizerInit :: BS.ByteString -> Int -> BS.ByteString -> (PromptTokens, Vocabulary)
tokenizerInit file size prompt = (bpeEncode prompt vocab vocabScores, vocab)
  where
    (vocab, vocabScores) = parseTokens (BS.drop 4 file) size

type VocabularyIndex = Map.Map BS.ByteString Int

-- Keeps the first index when a token appears several times
vocabularyIndex :: Vocabulary -> VocabularyIndex
vocabularyIndex vocab = Map.fromListWith min (zip vocab [0 ..])

strLookup :: BS.ByteString -> VocabularyIndex -> Int
strLookup = Map.findWithDefault (-1)

applyBPEMerges :: VocabularyIndex -> [Token] -> Vocabulary -> VocabularyScores -> PromptTokens
applyBPEMerges vocabIndex tokens vocab vocabScores = case findBestPair tokens of
  Just (bestIndex, bestToken) ->
    applyBPEMerges vocabIndex (mergePair bestIndex bestToken tokens) vocab vocabScores
  Nothing ->
    tokens
  where
    -- The mergeable pair with the highest score, the leftmost one on ties
    findBestPair :: [Token] -> Maybe (Int, Token)
    findBestPair tokens' = selectBest <$> NE.nonEmpty candidates
      where
        candidates =
          [ (vocabScores !! pos, (count, fromIntegral pos))
          | (count, Token tokenPrev, Token tokenNext) <- zip3 [0 ..] tokens' (drop 1 tokens'),
            let pos = strLookup ((vocab !! fromIntegral tokenPrev) `BS.append` (vocab !! fromIntegral tokenNext)) vocabIndex,
            pos /= -1
          ]
        selectBest = snd . foldl1 (\best next -> if fst next > fst best then next else best)

    mergePair :: Int -> Token -> [Token] -> [Token]
    mergePair count token tokens' =
      take count tokens' ++ [token] ++ drop (count + 2) tokens'

-- Encodes the prompt, after a leading space like the reference tokenizer
bpeEncode :: BS.ByteString -> Vocabulary -> VocabularyScores -> PromptTokens
bpeEncode prompt vocab vocabScores
  | BS.null prompt = []
  | otherwise = applyBPEMerges vocabIndex (concatMap encodeCharacter (" " : utf8Characters prompt)) vocab vocabScores
  where
    vocabIndex = vocabularyIndex vocab
    -- Characters missing from the vocabulary are encoded byte by byte: the
    -- byte tokens come right after <unk>, <s> and </s>
    encodeCharacter character = case Map.lookup character vocabIndex of
      Just idx -> [fromIntegral idx]
      Nothing -> [fromIntegral byte + 3 | byte <- BS.unpack character]

-- Splits after each complete UTF-8 character (at most 4 bytes)
utf8Characters :: BS.ByteString -> [BS.ByteString]
utf8Characters bytes
  | BS.null bytes = []
  | otherwise = character : utf8Characters rest
  where
    isContinuation byte = byte .&. 0xC0 == 0x80
    continuation = BS.takeWhile isContinuation (BS.take 3 (BS.drop 1 bytes))
    (character, rest) = BS.splitAt (1 + BS.length continuation) bytes

-- Text to print for a token, given the previous one
decodeToken :: Vocabulary -> Token -> Token -> BS.ByteString
decodeToken vocab previous (Token token) = case rawByte piece of
  Just byte
    | isControl byte -> ""
    | otherwise -> BS.singleton byte
  Nothing -> piece
  where
    word = vocab !! fromIntegral token
    -- The space added in front of the text is not part of it
    piece
      | previous == 1 = fromMaybe word (BS.stripPrefix " " word)
      | otherwise = word
    isControl byte = (byte < 0x20 && (byte < 0x09 || byte > 0x0D)) || byte == 0x7F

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

-- Threads kept alive for the whole run, each waiting for its next job
data WorkerPool = WorkerPool
  { poolSize :: Int, -- including the calling thread
    poolJobs :: [MVar (IO ())]
  }

newWorkerPool :: Int -> IO WorkerPool
newWorkerPool size = do
  setNumCapabilities size
  jobs <- forM [1 .. size - 1] $ \i -> do
    job <- newEmptyMVar
    void $ forkOn i $ forever $ do
      run <- takeMVar job
      run
    return job
  return WorkerPool {poolSize = size, poolJobs = jobs}

-- Runs the action for every index in [0, count), returning once all are done.
-- Must not be nested. The first failure, if any, is rethrown in the caller.
parallelFor :: WorkerPool -> Int -> (Int -> IO ()) -> IO ()
parallelFor WorkerPool {poolJobs} count action = do
  counter <- newIORef 0
  let loop = do
        i <- atomicModifyIORef' counter (\n -> (n + 1, n))
        when (i < count) $ action i >> loop
      attempt = try loop :: IO (Either SomeException ())
  pending <- forM (take (count - 1) poolJobs) $ \job -> do
    done <- newEmptyMVar
    putMVar job (attempt >>= putMVar done)
    return done
  own <- attempt
  others <- mapM takeMVar pending
  either throwIO return $ sequence_ (own : others)

parallelTraverse :: [a] -> (a -> IO b) -> TransformerResult [b]
parallelTraverse items action = do
  pool <- asks workerPool
  liftIO $ do
    slots <- forM items $ \item -> do
      slot <- newEmptyMVar
      return (item, slot)
    let jobs = Map.fromDistinctAscList (zip [0 ..] slots)
    parallelFor pool (length slots) $ \i -> do
      let (item, slot) = jobs Map.! i
      result <- action item
      putMVar slot $! result
    mapM (takeMVar . snd) slots

--------------------------------------------------------------------------------
-- LLM Structure
--------------------------------------------------------------------------------

-- Writes the products of rows [from, to) with the vector into the output.
-- Four rows are computed side by side: each keeps its own running sum, so the
-- CPU can overlap the additions while every sum is still added up in order.
multiplyRows :: Array2D -> V.Vector Float -> MVectorFloat -> Int -> Int -> IO ()
multiplyRows (Array2D items rows cols) vec out from to
  | from < 0 || to > rows || rows > MV.length out || cols /= V.length vec || rows * cols > V.length items =
      error "multiplyRows: dimension mismatch"
  | otherwise = goRows from
  where
    goRows !row
      | row + 4 <= to = four row (row * cols) 0 0 0 0 0
      | row < to = one row (row * cols) 0 0
      | otherwise = return ()

    four :: Int -> Int -> Int -> Float -> Float -> Float -> Float -> IO ()
    four !row !start !col !a !b !c !d
      | col + 4 <= cols =
          -- Same sums, four columns per iteration to reduce loop overhead
          let !x0 = V.unsafeIndex vec col
              !x1 = V.unsafeIndex vec (col + 1)
              !x2 = V.unsafeIndex vec (col + 2)
              !x3 = V.unsafeIndex vec (col + 3)
              add !acc !i =
                acc + V.unsafeIndex items i * x0
                  + V.unsafeIndex items (i + 1) * x1
                  + V.unsafeIndex items (i + 2) * x2
                  + V.unsafeIndex items (i + 3) * x3
              !i0 = start + col
              !i1 = i0 + cols
              !i2 = i1 + cols
              !i3 = i2 + cols
           in four row start (col + 4) (add a i0) (add b i1) (add c i2) (add d i3)
      | col < cols =
          let x = V.unsafeIndex vec col
              i = start + col
              at k = V.unsafeIndex items k * x
           in four row start (col + 1) (a + at i) (b + at (i + cols)) (c + at (i + 2 * cols)) (d + at (i + 3 * cols))
      | otherwise = do
          MV.unsafeWrite out row a
          MV.unsafeWrite out (row + 1) b
          MV.unsafeWrite out (row + 2) c
          MV.unsafeWrite out (row + 3) d
          goRows (row + 4)

    one :: Int -> Int -> Int -> Float -> IO ()
    one !row !start !col !a
      | col < cols = one row start (col + 1) (a + V.unsafeIndex items (start + col) * V.unsafeIndex vec col)
      | otherwise = MV.unsafeWrite out row a >> goRows (row + 1)

-- Vector multiplication by a Matrix, on the calling thread
matrixVectorMult :: Array2D -> V.Vector Float -> IO (V.Vector Float)
matrixVectorMult matrix vec = do
  out <- MV.unsafeNew (nrows matrix)
  multiplyRows matrix vec out 0 (nrows matrix)
  V.unsafeFreeze out

-- Vector multiplication by a Matrix, shared between the workers
parallelMatrixVectorMult :: Array2D -> V.Vector Float -> TransformerResult (V.Vector Float)
parallelMatrixVectorMult matrix !vec = do
  pool <- asks workerPool
  liftIO $ do
    let rows = nrows matrix
        -- A few chunks per worker evens out the load; multiples of 4 suit multiplyRows
        chunk = max 4 (4 * (rows `div` (16 * poolSize pool)))
        chunks = (rows + chunk - 1) `div` chunk
    out <- MV.unsafeNew rows
    parallelFor pool chunks $ \i ->
      multiplyRows matrix vec out (i * chunk) (min rows ((i + 1) * chunk))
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

embed :: EmbeddingComponent -> Token -> TransformerResult TokenVector
embed embedding (Token tokenCode) = do
  let
    vocab = vocabulary embedding
    rowStart = fromIntegral tokenCode * ncols vocab
    tokenVector = TokenVector $ V.slice rowStart (ncols vocab) (items2D vocab)
  return tokenVector

applyRotation :: RotaryEncodingComponent -> StepCount -> TokenVector -> TokenVector
applyRotation (RotaryEncodingComponent freqCos freqSin) (StepCount step) (TokenVector inputVector) =
  TokenVector $ V.imap rotate inputVector
  where
    cosFrequencies = getRow step freqCos
    sinFrequencies = getRow step freqSin
    -- Elements are (real, imaginary) pairs
    rotate i x
      | even i = x * cosValue - (inputVector V.! (i + 1)) * sinValue
      | otherwise = (inputVector V.! (i - 1)) * sinValue + x * cosValue
      where
        cosValue = cosFrequencies V.! (i `div` 2)
        sinValue = sinFrequencies V.! (i `div` 2)

runFeedForward :: FeedForwardNetworkComponent -> TokenVector -> TransformerResult (V.Vector Float)
runFeedForward feedForwardNetwork inputToken = do
  let
    rmsFfnWeights = fRMSFfn feedForwardNetwork
    w1 = fW1 feedForwardNetwork
    w2 = fW2 feedForwardNetwork
    w3 = fW3 feedForwardNetwork
    TokenVector normalizedInput = rmsNorm inputToken rmsFfnWeights
  gateOutput' <- parallelMatrixVectorMult w1 normalizedInput
  upProjectionOutput' <- parallelMatrixVectorMult w3 normalizedInput
  let gateOutput = V.map sigmoidLinearUnit gateOutput'
  parallelMatrixVectorMult w2 $! V.zipWith (*) gateOutput upProjectionOutput'

-- Per-head attention computation
singleHeadAttention :: HeadCache -> TokenVector -> StepCount -> Int -> IO TokenVector
singleHeadAttention (HeadCache kc vc) (TokenVector qHead) (StepCount stepInt) headDim = do
  -- Safe because everything read from the caches is consumed before returning
  kVec <- V.unsafeFreeze kc
  vVec <- V.unsafeFreeze vc
  let scaling = sqrt (fromIntegral headDim :: Float)
      sequenceLength = stepInt + 1
      keys = Array2D {items2D = kVec, nrows = sequenceLength, ncols = headDim}
  rawScores <- matrixVectorMult keys qHead
  let !headScores = softmax (V.map (/ scaling) rawScores) sequenceLength
  result <- MV.replicate headDim 0.0
  forM_ [0 .. sequenceLength - 1] $ \pos -> do
    let !score = headScores V.! pos
        !vSlice = V.slice (pos * headDim) headDim vVec
        go !i = when (i < headDim) $ do
          acc <- MV.unsafeRead result i
          MV.unsafeWrite result i (acc + score * V.unsafeIndex vSlice i)
          go (i + 1)
    go 0
  TokenVector <$> V.unsafeFreeze result

-- One head: QKV projections, rotary encoding, cache update and attention
runHead :: SingleHeadComponent -> HeadCache -> StepCount -> Int -> TokenVector -> IO TokenVector
runHead headComp headCache step headDim (TokenVector normalizedInput) = do
  q <- matrixVectorMult (wqHead headComp) normalizedInput
  k <- matrixVectorMult (wkHead headComp) normalizedInput
  v <- matrixVectorMult (wvHead headComp) normalizedInput
  let rotated = applyRotation (rotary headComp) step . TokenVector
      !q' = rotated q
  updateCache (headKeyCache headCache) step headDim (rotated k)
  updateCache (headValueCache headCache) step headDim (TokenVector v)
  singleHeadAttention headCache q' step headDim

-- Per-head cache update
updateCache :: MVectorFloat -> StepCount -> Int -> TokenVector -> IO ()
updateCache cache (StepCount step) headDim (TokenVector slice) =
  V.copy (MV.slice (step * headDim) headDim cache) slice

runLayer :: MultiHeadAttentionComponent -> FeedForwardNetworkComponent -> LayerAttentionCache -> TokenVector -> StepCount -> TransformerResult (TokenVector, LayerAttentionCache)
runLayer mha feedForwardNetwork layerCache inputToken step = do
  network <- asks modelConfig
  let rmsWeights = rmsAtt mha
      !normalizedInput = rmsNorm inputToken rmsWeights
      headDim = headDimension network

  headOutputs <- parallelTraverse (zip (heads mha) (multiHeadCache layerCache)) $ \(headComp, headCache) ->
    runHead headComp headCache step headDim normalizedInput

  let multiHeadOut = V.concat [vec | TokenVector vec <- headOutputs]
  attentionDelta <- parallelMatrixVectorMult (mWo mha) multiHeadOut
  let
      TokenVector inputVector = inputToken
      !tokenAfterAttention = V.zipWith (+) inputVector attentionDelta

  -- Apply FFN
  ffnOut <- runFeedForward feedForwardNetwork (TokenVector tokenAfterAttention)
  let !finalToken = V.zipWith (+) tokenAfterAttention ffnOut

  return (TokenVector finalToken, layerCache)

runLayers :: [TransformerLayerComponent] -> [LayerAttentionCache] -> TokenVector -> StepCount -> TransformerResult (TokenVector, [LayerAttentionCache])
runLayers [] [] tv _ = return (tv, [])
runLayers (layer : restLayers) (layerCaches : restCaches) tv step = do
  let mha = multiHeadAttention layer
      ffn = feedforwardNetwork layer
  (tv', updatedLayerCaches) <- runLayer mha ffn layerCaches tv step
  (tv'', restUpdated) <- runLayers restLayers restCaches tv' step
  return (tv'', updatedLayerCaches : restUpdated)
runLayers (_ : _) [] _ _ = fail "Mismatch: Non-empty layers but empty caches"
runLayers [] (_ : _) _ _ = fail "Mismatch: Empty layers but non-empty caches"

-- classifier logits for a given token vector
transformerLogits :: TransformerDecoderComponent -> TokenVector -> TransformerResult TokenVector
transformerLogits dec tokenVector = do
  let
      rmsWeight = rmsFinalWeight (modelEmbedding dec)
      TokenVector tokenWithRms = rmsNorm tokenVector rmsWeight
  TokenVector <$> parallelMatrixVectorMult (classifier (modelEmbedding dec)) tokenWithRms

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
  inputTokenVector <- embed embeddingLayer inputTokenCode
  (outputTokenVector, updatedCache) <- runLayers layers (layerCache decoderCache) inputTokenVector stepCount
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

sampleToken :: Sampler -> RandomState -> V.Vector Float -> (Token, RandomState)
sampleToken Sampler {samplerTemperature = temperature, samplerTopP = topP} random logits
  | temperature == 0.0 = (fromIntegral (V.maxIndex logits), random)
  | topP <= 0 || topP >= 1 = (fromIntegral (drawIndex coin probabilities), random')
  | otherwise = (sampleTopP topP coin probabilities, random')
  where
    probabilities = softmax (V.map (/ temperature) logits) (V.length logits)
    (coin, random') = nextRandom random

-- First index where the cumulative weight exceeds the threshold
drawIndex :: Float -> V.Vector Float -> Int
drawIndex threshold weights = min (V.length weights - 1) $
  V.length $ V.takeWhile (<= threshold) $ V.scanl1' (+) weights

-- Samples from the smallest set of tokens whose total probability exceeds topP
sampleTopP :: Float -> Float -> V.Vector Float -> Token
sampleTopP topP coin probabilities = fromIntegral $ fst $ sorted V.! drawIndex (coin * total) kept
  where
    -- Tokens below the cutoff can't be part of the set, so there is no need to sort them
    cutoff = (1 - topP) / fromIntegral (V.length probabilities - 1)
    sorted = V.fromList $ sortBy (comparing (Down . snd)) $ V.toList $
      V.filter ((>= cutoff) . snd) $ V.indexed probabilities
    weights = V.map snd sorted
    kept = V.take (drawIndex topP weights + 1) weights
    total = V.foldl' (+) 0 kept

generateNextToken :: StepCount -> PromptTokens -> Sampler -> Token -> RandomState -> TransformerResult (Token, RandomState)
generateNextToken timestep promptTokens sampler tokenCode random = do
  TokenVector logits <- transformer tokenCode timestep
  let StepCount step = timestep
  return $ case drop step promptTokens of
    promptToken : _ -> (promptToken, random)
    [] -> sampleToken sampler random logits

-- Prints the generated text and returns the number of steps
generateTokens :: StepCount -> PromptTokens -> Sampler -> Vocabulary -> RandomState -> TransformerResult StepCount
generateTokens maxSteps promptTokens sampler vocab = go (StepCount 0) 1
  where
    go timestep token random
      | timestep >= maxSteps || (timestep /= StepCount 0 && token == 1) = return timestep
      | otherwise = do
          (nextToken, random') <- generateNextToken timestep promptTokens sampler token random
          liftIO $ BS.putStr $ decodeToken vocab token nextToken
          liftIO $ hFlush stdout
          go (timestep + StepCount 1) nextToken random'

-- The exact bytes given on the command line, whatever the locale
argumentBytes :: String -> IO BS.ByteString
argumentBytes argument = do
  encoding <- getFileSystemEncoding
  BS.fromStrict <$> GF.withCStringLen encoding argument packCStringLen

runModel :: BS.ByteString -> BS.ByteString -> Sampler -> Int -> Maybe Int -> Maybe String -> Maybe Int -> IO ()
runModel modelFileContent tokenizerFileContent sampler steps threads prompt seed = do
  processors <- getNumProcessors
  pool <- newWorkerPool $ max 1 $ fromMaybe (min 8 (processors `div` 2)) threads
  currentTime <- getPOSIXTime
  promptBytes <- argumentBytes (fromMaybe "" prompt)
  let
    -- The generator would only produce zeros from a zero seed
    seedValue = case seed of
      Just value | value > 0 -> fromIntegral value
      _ -> round currentTime
    initModel :: BS.ByteString -> ModelConfig
    initModel = BG.runGet parseModelConfigFile
    config = initModel modelFileContent
    maxSteps = if steps <= 0 then seqLen config else min steps (seqLen config)
    (promptTokens, vocab) = tokenizerInit tokenizerFileContent (vocabSize config) promptBytes
  attentionKV <- initDecoderCaches config
  putStrLn "<s>"
  startTime <- getPOSIXTime
  StepCount countTokens <- evalStateT (runReaderT (generateTokens (StepCount maxSteps) promptTokens sampler vocab (RandomState seedValue)) (Runtime config pool)) attentionKV
  endTime <- getPOSIXTime
  let duration :: Double
      duration = realToFrac (endTime - startTime)
      tokensPerSec :: Double
      tokensPerSec = fromIntegral countTokens / duration
  printf "\nduration: %.2fs - (%.02f tokens/s)\n" duration tokensPerSec
  return ()
