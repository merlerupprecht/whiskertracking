# ask for framerate 
import cv2

video = cv2.VideoCapture("Data/Input_Videos/OPI2757_20261026_1535_S2_B2_frontcam_cut.mp4") # oder .avi
fps = video.get(cv2.CAP_PROP_FPS)
print("Original FPS:", fps)
video.release()

import cv2
import numpy as np
import matplotlib.pyplot as plt

def deblur_whisker_frame(gray_img, size=15, angle=0, eps=0.01, pad=30):
   """
   Macht Motion Blur mittels Wiener-Deconvolution rückgängig.
   - size: Geschätzte Whisker-Bewegungsstrecke in Pixeln (z. B. 10 bis 25)
   - angle: Richtungs-Winkel der Whisker-Bewegung in Grad (z. B. 0 = horizontal)
   - eps: Rausch-Filter-Parameter (kleiner = schärfer, aber mehr Rauschen)
   """
   # 1. Padding hinzufügen, um FFT-Randartefakte zu vermeiden
   padded_img = cv2.copyMakeBorder(gray_img, pad, pad, pad, pad, borderType=cv2.BORDER_REFLECT)

   # 2. Point Spread Function (PSF) / Bewegungs-Kernel erstellen
   kernel = np.zeros((size, size), dtype=np.float32)
   kernel[size // 2, :] = np.ones((size,), dtype=np.float32)
   m = cv2.getRotationMatrix2D((size // 2, size // 2), angle=angle, scale=1.0)
   kernel = cv2.warpAffine(kernel, m, dsize=(size, size))
   kernel /= np.sum(kernel)

   # 3. Kernel auf Bildgröße padden & Fourier-Transformieren
   pad_height = padded_img.shape[0] - kernel.shape[0]
   pad_width = padded_img.shape[1] - kernel.shape[1]
   
   pad_top = (pad_height + 1) // 2
   pad_bottom = pad_height // 2
   pad_left = (pad_width + 1) // 2
   pad_right = pad_width // 2

   kernel_padded = np.pad(kernel, [(pad_top, pad_bottom), (pad_left, pad_right)], mode='constant')
   kernel_padded = np.fft.fftshift(kernel_padded)
   fft_psf = np.fft.fft2(kernel_padded)

   # 4. FFT des Bildes berechnen
   ffts = np.fft.fft2(padded_img)

   # 5. Wiener Deconvolution (Filterung im Frequenzbereich)
   fft_psf_mag = np.conj(fft_psf) / (np.abs(fft_psf) ** 2 + eps)
   fft_result = ffts * fft_psf_mag  # Direktes Multiplizieren für Graustufen

   # 6. Rücktransformation ins Ortsbild
   iffts = np.fft.ifft2(fft_result)
   img_deblurred = iffts.real.clip(0, 255).astype(np.uint8)

   # 7. Croppen (Padding entfernen)
   img_deblurred_cropped = img_deblurred[pad:padded_img.shape[0] - pad, pad:padded_img.shape[1] - pad]

   return img_deblurred_cropped