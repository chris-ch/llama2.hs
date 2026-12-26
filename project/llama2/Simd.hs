{-# LANGUAGE MagicHash #-}
{-# LANGUAGE UnboxedTuples #-}

-- | Numeric loops over 4 floats at a time. They need GHC 9.12 or later, whose
-- native code generator supports 128-bit SIMD, which every x86-64 CPU has.
--
-- Nothing here checks bounds: that is up to the callers.
module Simd (dotProduct, addScaled) where

import qualified Foreign as F
import GHC.Exts
import GHC.IO (IO (IO))

-- | Dot product of two arrays of the given length. There are four running sums
-- of 4 lanes, so that the CPU can overlap the additions rather than wait for
-- the previous one. Reading the arrays in order matters just as much: working
-- on several matrix rows at once halves the speed when they aren't cached.
dotProduct :: Int -> Ptr Float -> Ptr Float -> IO Float
dotProduct !size (Ptr row) (Ptr input) = go 0 zero zero zero zero
  where
    !zero = broadcastFloatX4# 0.0#
    go :: Int -> FloatX4# -> FloatX4# -> FloatX4# -> FloatX4# -> IO Float
    go !i@(I# i#) a b c d
      | i + 16 <= size = go (i + 16) (add i# a) (add (i# +# 4#) b) (add (i# +# 8#) c) (add (i# +# 12#) d)
      | otherwise = return $! dotRest size row input i (sumLanes (plusFloatX4# (plusFloatX4# a b) (plusFloatX4# c d)))
    add :: Int# -> FloatX4# -> FloatX4#
    add i total = step row i (indexFloatOffAddrAsFloatX4# input i) total
    {-# INLINE add #-}

-- | Adds an array, multiplied by a factor, to the output.
addScaled :: Int -> Float -> Ptr Float -> Ptr Float -> IO ()
addScaled !size factor@(F# factor#) source@(Ptr source#) out@(Ptr out#) = go 0
  where
    !factors = broadcastFloatX4# factor#
    go :: Int -> IO ()
    go !i@(I# i#)
      | i + 4 <= size = do
          IO $ \s0 -> case readFloatOffAddrAsFloatX4# out# i# s0 of
            (# s1, y #) -> (# writeFloatOffAddrAsFloatX4# out# i# (step source# i# factors y) s1, () #)
          go (i + 4)
      | i < size = do
          x <- F.peekElemOff source i
          y <- F.peekElemOff out i
          F.pokeElemOff out i (y + factor * x)
          go (i + 1)
      | otherwise = return ()

-- | total + row[i .. i + 3] * x
step :: Addr# -> Int# -> FloatX4# -> FloatX4# -> FloatX4#
step row i x total = plusFloatX4# total (timesFloatX4# (indexFloatOffAddrAsFloatX4# row i) x)
{-# INLINE step #-}

sumLanes :: FloatX4# -> Float
sumLanes lanes = case unpackFloatX4# lanes of
  (# w, x, y, z #) -> (F# w + F# x) + (F# y + F# z)
{-# INLINE sumLanes #-}

-- | Finishes a dot product from the given index, one element at a time.
dotRest :: Int -> Addr# -> Addr# -> Int -> Float -> Float
dotRest !size row input = go
  where
    go !i@(I# i#) !total
      | i < size = go (i + 1) (total + F# (indexFloatOffAddr# row i#) * F# (indexFloatOffAddr# input i#))
      | otherwise = total
