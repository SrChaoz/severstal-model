import numpy as np


def rle_encode(mask):
    """
    Encode a binary mask to RLE format.
    
    Args:
        mask: numpy array, 1 - mask, 0 - background
        
    Returns:
        RLE string or empty string if mask is empty
    """
    pixels = mask.flatten()
    pixels = np.concatenate([[0], pixels, [0]])
    runs = np.where(pixels[1:] != pixels[:-1])[0] + 1
    runs[1::2] -= runs[::2]
    
    if len(runs) == 0:
        return ''
    
    return ' '.join(str(x) for x in runs)


def rle_decode(rle_string, shape):
    """
    Decode RLE string to binary mask.
    
    Args:
        rle_string: RLE encoded string
        shape: (height, width) of the mask
        
    Returns:
        numpy array, 1 - mask, 0 - background
    """
    if pd.isna(rle_string) or rle_string == '' or rle_string == ' ':
        return np.zeros(shape, dtype=np.uint8)
    
    s = rle_string.split()
    starts, lengths = [np.asarray(x, dtype=int) for x in (s[0:][::2], s[1:][::2])]
    starts -= 1
    ends = starts + lengths
    
    img = np.zeros(shape[0] * shape[1], dtype=np.uint8)
    for lo, hi in zip(starts, ends):
        img[lo:hi] = 1
    
    return img.reshape(shape)


def rle_to_mask(rle_string, shape):
    """
    Alias for rle_decode for compatibility.
    """
    return rle_decode(rle_string, shape)


def mask_to_rle(mask):
    """
    Alias for rle_encode for compatibility.
    """
    return rle_encode(mask)


# Import pandas for NaN checking
import pandas as pd
