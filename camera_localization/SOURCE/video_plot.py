import numpy as np
import cv2
import time
import sys
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.pyplot as plt
import os
import pickle

sys.path.append(os.getcwd()+"/SOURCE/")
from matching import *
from cal_RT import *


"======================================================================="
#INPUT : 
#OUTPUT : cap is returned
def get_cap():
	flag=0
	cap=None
	while(1):
		cap=cv2.VideoCapture(flag)
		ret, img1 = cap.read()
		if(ret==False):
			flag=(flag+1)%4
		else:
			break
	return cap
"======================================================================="





"======================================================================="
#INPUT : 
#OUTPUT : cap is returned
def camera_setup():

	#Choosing the Camera
	cap = get_cap()

	#Setting the Number of Frames to be skipped.
	no_of_frames_skipped = 5

	#Setting the Frame Rate
	fps = cap.get(cv2.CAP_PROP_FPS)
	ret = cap.set(cv2.CAP_PROP_FPS, no_of_frames_skipped)

	return cap
"======================================================================="






"======================================================================="
#INPUT : List of Images and Path where the data needs to be stored
#OUTPUT : Nothing, The video is written to the entered path.
def write_video(img_list, path = os.getcwd() + "/DATA/VIDEO/matching_using_klt.avi"):

	height, width, layers = img_list[0].shape
	size = (width, height)
	out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'DIVX'), 15, size)
	for i in range(len(img_list)):
		out.write(img_list[i])
	out.release()
"======================================================================="




"======================================================================="

def show_optical_flow_and_camera_movement(img, R, T, c, ax):

	#Display the Image
	cv2.imshow('frame', img)

	X = np.matmul(R.T,np.negative(T))
	
	print(X[0],"\t",X[1],"\t",X[2])
	
	ax.scatter3D(X[0], X[1], X[2])

	plt.pause(0.05)

	if(c>2000):
		c=1
		ax.cla()
	c+=1

"======================================================================="




"======================================================================="
def capture_video_and_plot():

	cap = camera_setup()

	#Capturing the First Frame
	ret, old_frame = cap.read()

	img_list = []

	prev_kp = []
	pickle.dump(prev_kp, open( os.getcwd() + "/DATA/temp/previous_keypoints.p", "wb" ) )

	c = 1		

	fig = plt.figure()
	ax = plt.axes(projection='3d')

	while(True):
	    
		#Capturing the New Frame
		ret, new_frame = cap.read()
		img3, R, T = returnRT(old_frame, new_frame)

		show_optical_flow_and_camera_movement(img3, R, T, c, ax)
		
		write = False
		#Appending the Generated Images to a List
		if(write):
			img_list.append(img3)

		old_frame = new_frame

		#On Exit
		if cv2.waitKey(1) & 0xFF == ord('q'):
			if(write):
				path = os.getcwd() + "/DATA/VIDEO/matching_using_klt.avi"
				write_video(img_list, path)
			break

		#print("Rotation Matrix : \n",R)
		#print("Translation Matrix : \n",T)
	# When everything done, release the capture
	cap.release()
	cv2.destroyAllWindows()
	plt.show()


capture_video_and_plot()


"""
def capture_video_and_plot():

	cap = get_cap()
	fig = plt.figure()
	ax = plt.axes(projection='3d')
	x = np.array([0,0,0])
	T = x
	c = 0
	i = 1
	while(True):

		print(T)
		ax.scatter3D(T[0], T[1], T[2])
		plt.pause(0.05)
		
		if(c>20):
			c=0
			ax.cla()
		c+=1

		if(i==1):
			ret, frame1 = cap.read()
			time.sleep(.0005)
			ret, frame2 = cap.read()
			i=2
		else :
			frame1 = frame2
			time.sleep(.005)s
			ret, frame2 = cap.read()

		gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
		gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)

		
		x = T
		(img3, R, T)= main_R_T(gray1, gray2)
		T = np.array(T)
		T = T + x

		cv2.imshow("Keypoints",img3)
	plt.show()

capture_video_and_plot()
"""