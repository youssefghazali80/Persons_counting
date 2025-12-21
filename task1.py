import sys
import os
import numpy as np
import matplotlib.pyplot as plt
import cv2
from scipy.stats import multivariate_normal

'''

BG_pivot is the same shape as the input image but with single channel, all pixels have value 1.

'''

class MOG():
    def __init__(self,height=None, width=None, number_of_gaussians=None, background_thresh=None, lr=None):
        self.number_of_gaussians = number_of_gaussians
        self.background_thresh = background_thresh
        self.dist_thresh = 20
        self.lr = lr
        self.height = height
        self.width = width
        self.mus = np.zeros((self.height,self.width, self.number_of_gaussians,3)) ## assuming using color frames
        self.sigmaSQs = np.zeros((self.height, self.width, self.number_of_gaussians)) ## all color channels share the same sigma and covariance matrices are diagnalized
        self.omegas = np.zeros((self.height, self.width, self.number_of_gaussians))
        for i in range(self.height):
            for j in range(self.width):
                self.mus[i,j]=np.array([[122, 122, 122]]*self.number_of_gaussians) ##assuming a [0,255] color channel
                self.sigmaSQs[i,j]=[36.0] * self.number_of_gaussians
                self.omegas[i,j]=[1.0 / self.number_of_gaussians] * self.number_of_gaussians
                
    def updateParam(self, img, BG_pivot): #finish this function
        # We will use vectorization as if we used for loops will make the program very slow.

        # Edit The shape of the image to be able to substract the mean from it 
        edited_size_image = img[:,:,None]
        
        # Compute the M_kt mask which decided if the pixel is matched with the gaussian distribution or not.
        dist = np.linalg.norm(edited_size_image - self.mus , axis = 3)
        M_kt = ( dist < 2.5  * np.sqrt(self.sigmaSQs) ).astype(int)

        # Update the weights of the gaussian
        self.omegas = (1 - self.lr) * self.omegas + self.lr * M_kt

        # Get the first match to upgrade the gaussian and the 
        cummative_sum = np.cumsum(M_kt,axis  = 2 )

        # Get the indices 
        first_match = (M_kt & (cummative_sum == 1) ).astype(int)


        # Formula: rho = alpha * Gaussian_PDF
        pi_term = (2 * np.pi) ** 1.5
        sigmas = np.sqrt(self.sigmaSQs)
        
        # Add epsilon (1e-6) to prevent division by zero
        denom = pi_term * (sigmas**3 + 1e-6)
        numer = np.exp(- (dist**2) / (2 * self.sigmaSQs + 1e-6))
        
        # Calculate the phros and multiply by the mask
        phros = self.lr * (numer / denom)  * first_match

        # Update the means
        self.mus = (1 -  phros[:,:,:,None]) * self.mus + phros[:,:,:,None] * edited_size_image

        # Compute the difference to use in updating the variances
        diff = edited_size_image - self.mus
        # Update the variances 
        self.sigmaSQs = (1 - phros) * self.sigmaSQs + phros * (np.mean(diff ** 2, axis=3))


        # Do the replacement step 
        # Getting the pixels that matched No Gaussian
        # We do this by checking if the last element of the cummative sum of the matching mask is zero
        #  
        Not_matched_pixels= (cummative_sum[:,:,-1] == 0 )

        # Replace the weakest gaussian which is the last gaussian mixture
        last_gaussian = self.number_of_gaussians - 1

        # replace of the weakest gaussian mean with the pixel new value.
        self.mus[Not_matched_pixels,last_gaussian] = img[Not_matched_pixels]
        self.sigmaSQs[Not_matched_pixels,last_gaussian] = 200
        self.omegas[Not_matched_pixels,last_gaussian] = 0.01




        # Normalize Weights
        self.omegas = self.omegas / np.sum(self.omegas, axis =2 ,keepdims=True)


        # Sort the gaussians
        sorting_criteria = self.omegas / (np.sqrt(self.sigmaSQs) + 1e-6)

        # Get the index of each element after sorting to update it 
        sorted_idx = np.argsort(sorting_criteria, axis=2)[:, :, ::-1]

        # sort the mean, the weigth, and the variance
        self.omegas = np.take_along_axis(self.omegas ,sorted_idx , axis = 2 )
        self.sigmaSQs = np.take_along_axis(self.sigmaSQs,sorted_idx,axis =2)
        
        # Edit the shape of the sorted_index matrix to be able to sort the means
        sorted_idx_4d = sorted_idx[:, :, :, None]
        self.mus = np.take_along_axis(self.mus, sorted_idx_4d, axis=2)

        # Also sort the matching variable.
        M_kt_sorted = np.take_along_axis(M_kt, sorted_idx, axis=2)
        # Determine which Gaussians are "Background" based on cumulative weight
        cum_weights = np.cumsum(self.omegas, axis=2)
        
        # The first Gaussian is always background.
        # Subsequent ones are background only if the sum BEFORE them was < Threshold
        is_gaussian_background = np.zeros_like(M_kt_sorted, dtype=bool)
        is_gaussian_background[:, :, 0] = True 
        
        
        
        is_gaussian_background[:, :, 1:] = (cum_weights[:, :, :-1] < self.background_thresh)
        
        # =========================================================
        # 10. GENERATE FINAL MASK
        # =========================================================
        # A pixel is Background if it matched a Gaussian that is marked as Background
        pixel_is_background = np.any(M_kt_sorted & is_gaussian_background, axis=2)

        # Take background pivots into considerations.
        pixel_is_background = pixel_is_background & (BG_pivot > 0)

        
        # make the pixels which is marked as background black while the foregrounds pixels white to produce the mask
        foreground_mask = np.where(pixel_is_background, 0, 255).astype(np.uint8)
        
        return foreground_mask








def main ():


    first_image = cv2.imread('imgs/0001.jpg')

    H,W,channels = first_image.shape
    mog = MOG(height=H, width=W, number_of_gaussians=3, background_thresh=0.5, lr=0.01)
    
    # Reshape init_img to (H, W, 1, 3) to broadcast to all Gaussians
    init_img_reshaped = first_image[:, :, None, :]

    # Set the Means (mus) of ALL Gaussians to the pixel values of the first frame
    # this helps us instead of making all the pixels of the background to be black because this 
    # needs many frames to adapt to the foreground and the background if we have a huge number of frames
    # this step is not needed at all.
    # or if we have the image of the background only this step will result in a very accurate result.
    mog.mus = np.tile(init_img_reshaped, (1, 1, mog.number_of_gaussians, 1))
    
    #Increase initial variance slightly to be more forgiving at the start
    mog.sigmaSQs[:] = 200.0



    for i in range(1,4):#display first 3 labeled foreground images
        img = cv2.imread('imgs/{:04d}.jpg'.format(i))
        H,W,channels = img.shape  
        label_img = mog.updateParam(img, np.ones(img.shape[:2]))
        cv2.imwrite('label{:04d}.jpg'.format(i), label_img)
        # Optional: Display the images as requested
        cv2.imshow('Foreground Mask', label_img)
        cv2.waitKey(0) # Wait 30ms
    cv2.destroyAllWindows()    
    

if __name__ == "__main__":
    main()    