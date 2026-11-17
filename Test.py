def get_temporal_derivative_mask(prev_gray, curr_gray, threshold=8):
   diff = curr_gray.astype(np.int16) - prev_gray.astype(np.int16)
   mask = (diff > threshold).astype(np.uint8) * 255
   return mask