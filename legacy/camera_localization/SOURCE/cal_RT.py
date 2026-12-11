#Import Headers
import os
import cv2
from matplotlib import pyplot as plt
import numpy as np
import math
from mpl_toolkits.mplot3d import Axes3D
import time
import sys
sys.path.append(os.getcwd()+"/SOURCE/")
from matching import *
from callibrate import *






"======================================================================="
#INPUT : Normalized Key points of First and Second Image.
#OUTPUT : Fundamental Matrix using 8-Point Algorithm.
def Calculate_Fundamental_Matrix(list_kp1,list_kp2):
	a_n = []

	for i in range(len(list_kp1)):
		temp = [list_kp2[i][0]*list_kp1[i][0],list_kp2[i][0]*list_kp1[i][1], list_kp2[i][0], list_kp2[i][1]*list_kp1[i][0], list_kp2[i][1]*list_kp1[i][1], list_kp2[i][1], list_kp1[i][0], list_kp1[i][1], 1.0] 
		a_n.append(temp)
	
	a_n = np.reshape(a_n,(len(a_n), len(a_n[0])))

	u, d, v = np.linalg.svd(np.matmul(a_n.T,a_n))
	Fa = v[-1]
	Fa = np.reshape(Fa,(3,3))
	ua, da, va = np.linalg.svd(Fa)      
	da = np.diag(np.array([da[0], da[1], 0]))

	F = np.matmul(np.matmul(ua,da),va)
	return F
"======================================================================="





"======================================================================="
#INPUT : Un-Normalized Key points of First and Second Image.
#OUTPUT : Normalization Matrix for First Image and Normalization Matrix for Second Image
def get_normalization_mat(kp1,kp2):
    if(len(kp1)!= len(kp2)):
        print("Number of points do not match.")

    mean_1 = np.mean(kp1,axis=0)
    s1 = np.sqrt(2) / np.std(kp1) 
    T1 = np.array([[s1, 0, -s1 * mean_1[0]],
                      [0, s1, -s1 * mean_1[1]],
                      [0, 0, 1]])

    mean_2 = np.mean(kp2,axis=0)
    s2= np.sqrt(2) / np.std(kp1)
    T2 = np.array([[s2, 0, -s2 * mean_2[0]],
                      [0, s1, -s2 * mean_2[1]],
                      [0, 0, 1]])

    return(T1,T2)
"======================================================================="





"======================================================================="
#INPUT : Un-Normalized Key points of First and Second Image.
#OUTPUT : Normalized Fundamental Matrix
def Calculate_Normalized_Fundamental_Matrix(kp1,kp2):

    kp1=np.array(kp1)
    kp2=np.array(kp2)

    Z=np.ones((kp1.shape[0],1))

    #Making the Keypoints Homogeneous
    kph1=np.append(kp1,Z,axis=-1)
    kph2=np.append(kp2,Z,axis=-1)

    #Getting the Normalization Matrices
    T1,T2=get_normalization_mat(kp1,kp2)

    #Normalizing the Keypoints by multiplying with the Normalization Matrix
    kp1_norm = np.dot(T1, kph1.T).T
    kp2_norm = np.dot(T2, kph2.T).T
   
   	#Transferring Back to Euclidean Coordinates as Calculate_Fundamental_Matrix takes Euclidean Coordinaes as Input
    kp1_norm =kp1_norm[:,[0,1]]
    kp2_norm =kp2_norm[:,[0,1]]

    #Getting the Normalized Fundamental Matrix.
    F=Calculate_Fundamental_Matrix(kp1_norm,kp2_norm)
    F = np.dot(T1.T, np.dot(F, T2))
    F=F/F[-1][-1]
    
    return F
"======================================================================="

"======================================================================="
#INPUT : Normalized Key points of First and Second Image.
#OUTPUT : Essential Matrix
def Calculate_Score_Essential_Matrix(list_kp1,list_kp2, E):
	score = 0
	for i in range(list_kp1.shape[0]):
		kp1 = np.reshape(list_kp1[i],(1,3))
		kp2 = np.reshape(list_kp2[i],(3,1))
		score += abs(np.matmul(kp1,np.matmul(E,kp2)))
	return score/list_kp1.shape[0]

"======================================================================="
#INPUT : Normalized Key points of First and Second Image.
#OUTPUT : Essential Matrix
def Calculate_Essential_Matrix(list_kp1,list_kp2, F=None,K = calculate_K()):

	kp1=np.array(list_kp1)
	kp2=np.array(list_kp2)

	Z=np.ones((kp1.shape[0],1))

	#Making the Keypoints Homogeneous
	kph1=np.append(kp1,Z,axis=-1)
	kph2=np.append(kp2,Z,axis=-1)

	#Getting the Normalization Matrices
	T1,T2=get_normalization_mat(kp1,kp2)

	#Normalizing the Keypoints by multiplying with the Normalization Matrix
	kp1_norm = np.dot(T1, kph1.T).T
	kp2_norm = np.dot(T2, kph2.T).T

	list_kp1 = np.matmul(kp1_norm,np.linalg.inv(K).T)
	list_kp2 = np.matmul(kp2_norm,np.linalg.inv(K))

	a_n = []
	for i in range(len(list_kp1)):
		temp = [list_kp2[i][0]*list_kp1[i][0],list_kp2[i][0]*list_kp1[i][1], list_kp2[i][0], list_kp2[i][1]*list_kp1[i][0], list_kp2[i][1]*list_kp1[i][1], list_kp2[i][1], list_kp1[i][0], list_kp1[i][1], 1.0] 
		a_n.append(temp)
	
	a_n = np.reshape(a_n,(len(a_n), len(a_n[0])))

	u, d, v = np.linalg.svd(np.matmul(a_n.T,a_n))
	Ea = v[np.argmin(d)]
	Ea = np.reshape(Ea,(3,3))
	ua, da, va = np.linalg.svd(Ea)
	da = np.diag(np.array([1, 1, 0]))
	E = np.matmul(np.matmul(ua,da),va)
	#print("The score is : ",Calculate_Score_Essential_Matrix(list_kp1,list_kp2, E))

	return E
"======================================================================="

"======================================================================="
#INPUT : Normalized Key points of First and Second Image.
#OUTPUT : Essential Matrix
def Calculate_Essential_Matrix_CV(list_kp1,list_kp2, F=None,K = calculate_K()):
	list_kp1 = np.array(list_kp1)
	list_kp2 = np.array(list_kp2)
	E = cv2.findEssentialMat(list_kp1, list_kp2, K)
	E = E[0]
	return E
"======================================================================="


"======================================================================="
#INPUT : Essential Matrix
#OUTPUT : Rotation and Translation Vector
def Calculate_R_and_T(E):
	U, S, Vt = np.linalg.svd(E)
	W = np.array([0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]).reshape(3, 3)

	#First Pair
	R1 = np.matmul(np.matmul(U,W),Vt)
	T1 = U[:, 2]

	#Second Pair
	R2 = np.matmul(np.matmul(U,W),Vt)
	T2 = - U[:, 2]


	#Third pair
	R3 = np.matmul(np.matmul(U,W.T),Vt)
	T3 = U[:, 2]

	#Fourth Pair
	R4 = np.matmul(np.matmul(U,W.T),Vt)
	T4 = - U[:, 2]

	return(R1,T1)
"======================================================================="





"======================================================================="
#INPUT : Two Images
#OUTPUT : Rotation and Translation Vector
def returnRT(img1,img2):
	list_kp1, list_kp2, img3 = find_keypoints(img1, img2, no_matches = 8)

	E = Calculate_Essential_Matrix(list_kp1, list_kp2)
	print("Without Open_CV : \n", E)
	
	E_CV = Calculate_Essential_Matrix_CV(list_kp1, list_kp2)
	print("From Open_CV : \n", E_CV,"\n\n\n")
	
	R , T= Calculate_R_and_T(E_CV)
	R = np.reshape(R,(3,3))
	T = np.reshape(T,(3,1))
	
	return (img3, R, T)

"======================================================================="