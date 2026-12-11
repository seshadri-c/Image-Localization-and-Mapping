# Import Headers
import numpy as np
import cv2
from matplotlib import pyplot as plt
import time
from skimage import exposure
import os
import pickle



"======================================================================="
#INPUT : Two Images (Previous One, New One, Keypoints of Previous Image, no_matches to consider)
#OUTPUT : Key Points of both the images.
def find_keypoints(old_frame, new_frame, no_matches=8):

    feature_params = dict(maxCorners=100, qualityLevel=0.1,
                          minDistance=100, blockSize=5)
    lk_params = dict(winSize=(50, 50), maxLevel=50, criteria=(
        cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03))

    #Converting the Images to Gray-Scale
    old_gray = cv2.cvtColor(old_frame, cv2.COLOR_BGR2GRAY)
    new_gray = cv2.cvtColor(new_frame, cv2.COLOR_BGR2GRAY)

    #What we are doing I dont know.
    img=old_gray
    p2 = np.percentile(img, 2)
    p98 = np.percentile(img, 97)
    old_gray = exposure.rescale_intensity(img, in_range=(p2, p98))
    img=new_gray
    p2 = np.percentile(img, 2)
    p98 = np.percentile(img, 97)
    new_gray = exposure.rescale_intensity(img, in_range=(p2, p98))

    prev_kp = pickle.load(open( os.getcwd() + "/DATA/temp/previous_keypoints.p", "rb" ) )

    #If This is the Not the First Image
    if(len(prev_kp) != 0):
        p0 = prev_kp
        p1, st, err = cv2.calcOpticalFlowPyrLK(old_gray, new_gray, p0, None, **lk_params)
        
        #If we cannot findout the Optical Flow for all the corresponding key points of the previous image.
        if(sum(st)[0] != no_matches):
            #print("New")
            prev_kp = []
        """
        else:
            print("Old")
        """
    #If the first image came or not all correspondences are found.
    if(len(prev_kp) == 0):
        p0 = cv2.goodFeaturesToTrack(old_gray, mask=None, **feature_params)
        p0 = p0[:no_matches]
        p1, st, err = cv2.calcOpticalFlowPyrLK(old_gray, new_gray, p0, None, **lk_params)

    kp1 = []
    for p in p0:
        kp1.append((int(round(p[0, 0])), int(round(p[0, 1]))))

    kp2 = []
    for p in p1:
        kp2.append((int(round(p[0, 0])), int(round(p[0, 1]))))

    pickle.dump(p1, open( os.getcwd() + "/DATA/temp/previous_keypoints.p", "wb" ) )

    img = draw_matches(new_frame, kp1, kp2)
    return (kp1, kp2, img)
"======================================================================="





"======================================================================="
#INPUT : Second Image and keypoints of Corresponding Images.
#OUTPUT : Third Image where  the Optical Flow is drawn.
def draw_matches(img2, kp_img1, kp_img2):

    for i in range(min(len(kp_img1), len(kp_img2))):
        kp1 = kp_img1[i]
        kp2 = kp_img2[i]

        cv2.circle(img2, (kp1[0], kp1[1]), 10, (255, 0, 0), 3)
        cv2.line(img2, kp1, kp2, (0, 255, 0), thickness=3, lineType=8)

    return img2
"======================================================================="