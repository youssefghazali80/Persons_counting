from task1 import MOG
import numpy as np
import cv2 
from scipy.spatial import distance




class Kalman_filter :
    def __init__ (self,init_pos):
        self.num_of_frames  = 0         # Tracks the number of frames that this person stayed in
        self.missed_frames  = 0         # Tracks the number of frames that this person missed.

        # Initialize the standard kalman filter for tracking
        # 4 parameters (x,y,dx, dy)
        # and the output we measure is (x , y ) which is the contour of the person centroid
        self.kalman_filter = cv2.KalmanFilter(4,2)

        # Transition Matrix (F): Defines how state changes over time
        # x_new = x + dx, y_new = y + dy
        self.kalman_filter.transitionMatrix = np.array([[1, 0, 1, 0],
                                             [0, 1, 0, 1],
                                             [0, 0, 1, 0],
                                             [0, 0, 0, 1]], np.float32)

        # Measurement Matrix (H): We only measure Position (x, y)
        self.kalman_filter.measurementMatrix = np.array([[1, 0, 0, 0],
                                              [0, 1, 0, 0]], np.float32)

        self.kalman_filter.statePost = np.array([[np.float32(init_pos[0])], 
                                      [np.float32(init_pos[1])], 
                                      [0], 
                                      [0]], np.float32)
        
        # Noise Covariance Matrices (Tune these if tracking is jittery)
        self.kalman_filter.processNoiseCov = np.eye(4, dtype=np.float32) * 0.03
        self.kalman_filter.measurementNoiseCov = np.eye(2, dtype=np.float32) * 0.5

    def predict(self):
        # Predict where the person SHOULD be
        prediction = self.kalman_filter.predict()
        return (int(prediction[0]), int(prediction[1]))
    
    def update(self, new_pos):
        # Update with the ACTUAL position found by MOG
        self.kalman_filter.correct(np.array([[np.float32(new_pos[0])], 
                                  [np.float32(new_pos[1])]], np.float32))


class Persons_tracker:
    def __init__ (self, max_dist_travelled_per_frame = 50):
        self.persons = []
        self.max_distance_travelled = max_dist_travelled_per_frame

    

    def update (self , centroids):
        predicted_points = []
        for per in self.persons :
            predicted_points.append(per.predict())
        

        # Check If we have persons in our tracker system and there are still person on the frame
        #   To use it in the update (correction) step.
        if len(self.persons) == 0 and len(centroids) > 0  :
            for centroid in centroids:
                self.persons.append(Kalman_filter(centroid))
            return self.persons
        # Case 2: No new centroids found
        if len(centroids) == 0:
            return self.persons
        
        # Compute all the distance between the predicted points of all 
        #     persons and all the actual persons locations
        dists = distance.cdist(predicted_points ,centroids)   

            # Assign each person to its nearest centroid by assigning each person to the centroid which has 
            # the lowest distance from.
        rows = dists.min(axis=1).argsort() # Sort trackers by closest match
        cols = dists.argmin(axis=1)[rows]

        used_rows = []
        used_cols = []
        
        for row , col in zip (rows,cols):
            # check if the tracker or the centroid has been used before or if the distance between
            # the predicted location and nearest centroid is short enough 
            if row in used_rows or col in used_cols or dists [row,col] > self.max_distance_travelled:
                continue
                
                # If not do the correction step for This person and add this person and this centroid 
                # to the  array that contains the used persons and centroids +
            self.persons[row].update(centroids[col])
            used_rows.append(row)
            used_cols.append(col)

                # Get the indices of the contours (centroids) that are not used to create a new person for them
        unused_contours_indices = []    
        for i in range (len (centroids)):
            if i not in used_cols:
                unused_contours_indices.append(i)

                # for every unused_contours this means that this contour is new person and
                #  we need to create a new kalman filter for this person
        for c in unused_contours_indices:
            self.persons.append(Kalman_filter(centroids[c]))

  


        return self.persons



def count_people (sequence_of_images):
    if (len(sequence_of_images) == 0 or len(sequence_of_images) < 15):
        print("The minimum sequences of frames is 15. please pass" \
        " a sequence of at least  15 frames ")
        return False
    first_image = sequence_of_images[0]
    H,W,channels = first_image.shape
    mog = MOG(height=H, width=W, number_of_gaussians=3, background_thresh=0.5, lr=0.1)

    
    # Reshape init_img to (H, W, 1, 3) to broadcast to all Gaussians
    init_img_reshaped = first_image[:, :, None, :]

    # Set the Means (mus) of ALL Gaussians to the pixel values of the first frame
    mog.mus = np.tile(init_img_reshaped, (1, 1, mog.number_of_gaussians, 1))
    

    
    #Increase initial variance slightly to be more forgiving at the start
    mog.sigmaSQs[:] = 200.0

    # Create a tracker that will track how many objects in the frame.
    tracker = Persons_tracker(max_dist_travelled_per_frame=70)
    for i in range (len(sequence_of_images)):
        frame = sequence_of_images[i].copy() # Copy to draw on later
        if i < 5 :
            mog.lr = 0.5  # fast learning at the beginning as we need to ovecome the fact that we do not have 
                            # any image of the clear background.
        else :
            mog.lr = 0.05    
        label_img = mog.updateParam(sequence_of_images[i], np.ones(sequence_of_images[i].shape[:2]))

        # Apply the median method to get rid of the noises in The foreground mask
        foreground_mask = cv2.medianBlur(label_img, 3)
        #foreground_mask = label_img.copy()
        # 1. Find Centroids (Measurments)
        contours, _ = cv2.findContours(foreground_mask, cv2.RETR_EXTERNAL ,cv2.CHAIN_APPROX_SIMPLE)
        centroids = [] 
        for cnt in contours :
                if cv2.contourArea(cnt) > 400: # the area of the contour of the person 
                    x, y, w, h = cv2.boundingRect(cnt)
                    cx, cy = int(x + w/2), int(y + h/2)
                    centroids.append((cx, cy))          

        # Update the tracker with the new contours
        tracked_objects = tracker.update(centroids)

        # 3. Draw Results
        for obj in tracked_objects:
            # Get the PREDICTED position from Kalman Filter
            px = int (obj.kalman_filter.statePost[0])
            py = int (obj.kalman_filter.statePost[1]) 
                
            cv2.circle(frame, (px, py), 5, (0, 0, 255), -1) 
        cv2.imshow('Noisy Foreground Mask', label_img)
        cv2.imshow('Foreground Mask', foreground_mask)
        cv2.imshow('Tracked People', frame)
        cv2.waitKey(0)
        
           
        # Print how many persons detected till this frame
        #print (f"Till frame number {i} we count {len(tracked_objects)} persons in the video")
    cv2.destroyAllWindows() 
    return len(tracked_objects)


def main ():

    sequence_of_images = []
    for i in range(1,16):#display first 3 labeled foreground images
        img = cv2.imread('imgs/{:04d}.jpg'.format(i))
        sequence_of_images.append(img)
    number_of_people = count_people(sequence_of_images)
    print (f"We found {number_of_people} in the video ")

if __name__ ==  "__main__":
    main()