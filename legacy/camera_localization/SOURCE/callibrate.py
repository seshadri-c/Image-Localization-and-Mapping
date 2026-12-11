#IMPORT HEADERS

import os
import cv2
import numpy as np
from matplotlib import pyplot as plt
from scipy import optimize as opt

#FUNCTION TO READ AND RETURN IMAGES

def read_images(path):
  
  img_list = []
  img_addr_list = os.listdir(path)
  img_addr_list.sort()
  img_list = [(cv2.imread(path + "/" + img_addr)) for img_addr in img_addr_list]
  return img_list

#FUNCTION TO RETURN CHESSBOARD CORNERS FROM IMAGE

def getChessboardCorners(images = None, visualize=False):
  
  objp = np.zeros((6*7,3), dtype=np.float64)
  objp[:,:2] = np.mgrid[0:7,0:6].T.reshape(-1,2)
  objp *= 1.0

  chessboard_corners = []
  image_points = []
  object_points = []
  correspondences = []

  ctr=0
  for img in images:
    gray = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
    ret, corners = cv2.findChessboardCorners(gray, (7,6),None)
    if ret:
      corners = corners.reshape(-1, 2)

      if corners.shape[0] == objp.shape[0] :
        image_points.append(corners)
        object_points.append(objp[:,:-1])
        correspondences.append([corners.astype(np.int), objp[:, :-1].astype(np.int)])

      if visualize:
        ec = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        cv2.drawChessboardCorners(ec, PATTERN_SIZE, corners, ret)
        cv2.imwrite("/content/chessboard_line_drawn/"+ str(ctr)+".png", ec)

    else:
      print ("Error in detection points", ctr)

    ctr+=1

  return correspondences

#FUNCTION TO RETURN NORMALIZATION MATRIX

def get_normalization_matrix(pts, name="A"):

  pts = pts.astype(np.float64)
  x_mean, y_mean = np.mean(pts, axis=0)
  var_x, var_y = np.var(pts, axis=0)

  s_x , s_y = np.sqrt(2/var_x), np.sqrt(2/var_y)


  n = np.array([[s_x, 0, -s_x*x_mean], [0, s_y, -s_y*y_mean], [0, 0, 1]])

  n_inv = np.array([ [1./s_x ,  0 , x_mean], [0, 1./s_y, y_mean] , [0, 0, 1] ])
  return n.astype(np.float64), n_inv.astype(np.float64)

#FUNCTION TO NORMALIZE POINTS

def normalize_points(chessboard_correspondences):

  views = len(chessboard_correspondences)
  ret_correspondences = []
  for i in range(views):
    imp, objp = chessboard_correspondences[i]

    N_x, N_x_inv = get_normalization_matrix(objp, "A")
    N_u, N_u_inv = get_normalization_matrix(imp, "B")

    hom_imp = np.array([ [[each[0]], [each[1]], [1.0]] for each in imp])
    hom_objp = np.array([ [[each[0]], [each[1]], [1.0]] for each in objp])

    normalized_hom_imp = hom_imp
    normalized_hom_objp = hom_objp

    for i in range(normalized_hom_objp.shape[0]):
      n_o = np.matmul(N_x,normalized_hom_objp[i])
      normalized_hom_objp[i] = n_o/n_o[-1]

      n_u = np.matmul(N_u,normalized_hom_imp[i])
      normalized_hom_imp[i] = n_u/n_u[-1]        
      
    normalized_objp = normalized_hom_objp.reshape(normalized_hom_objp.shape[0], normalized_hom_objp.shape[1])
    normalized_imp = normalized_hom_imp.reshape(normalized_hom_imp.shape[0], normalized_hom_imp.shape[1])

    normalized_objp = normalized_objp[:,:-1]        
    normalized_imp = normalized_imp[:,:-1]

    ret_correspondences.append((imp, objp, normalized_imp, normalized_objp, N_u, N_x, N_u_inv, N_x_inv))
    
  return ret_correspondences

#FUNCTION TO COMPUTE VIEW BASED HOMOGRAPHY

def compute_view_based_homography(correspondence, reproj = False):

  image_points = correspondence[0]
  object_points = correspondence[1]
  normalized_image_points = correspondence[2]
  normalized_object_points = correspondence[3]
  N_u = correspondence[4]
  N_x = correspondence[5]
  N_u_inv = correspondence[6]
  N_x_inv = correspondence[7]



  N = len(image_points)

  M = np.zeros((2*N, 9), dtype=np.float64)

  for i in range(N):
    X, Y = normalized_object_points[i] #A
    u, v = normalized_image_points[i] #B

    row_1 = np.array([ -X, -Y, -1, 0, 0, 0, X*u, Y*u, u])
    row_2 = np.array([ 0, 0, 0, -X, -Y, -1, X*v, Y*v, v])
    M[2*i] = row_1
    M[(2*i) + 1] = row_2



  u, s, vh = np.linalg.svd(M)

  h_norm = vh[np.argmin(s)]
  h_norm = h_norm.reshape(3, 3)

  h = np.matmul(np.matmul(N_u_inv,h_norm), N_x)

  h = h[:,:]/h[2, 2]



  if reproj:
    reproj_error = 0
    for i in range(len(image_points)):
      t1 = np.array([[object_points[i][0]], [object_points[i][1]], [1.0]])
      t = np.matmul(h, t1).reshape(1, 3)
      t = t/t[0][-1]
      formatstring = "Imp {0} | ObjP {1} | Tx {2}".format(image_points[i], object_points[i], t)
      reproj_error += np.sum(np.abs(image_points[i] - t[0][:-1]))
    reproj_error = np.sqrt(reproj_error/N)/100.0

  return h

#MINIMIZER FUNCTION

def minimizer_func(initial_guess, X, Y, h, N):

  x_j = X.reshape(N, 2)

  projected = [0 for i in range(2*N)]
  for j in range(N):
    x, y = x_j[j]
    w = h[6]*x + h[7]*y + h[8]

    projected[2*j] = (h[0] * x + h[1] * y + h[2]) / w
    projected[2*j + 1] = (h[3] * x + h[4] * y + h[5]) / w

  return (np.abs(projected - Y))**2

#FUNCTION TO FIND JACOBIAN

def jac_function(initial_guess, X, Y, h, N):
  x_j = X.reshape(N, 2)
  jacobian = np.zeros( (2*N, 9) , np.float64)
  for j in range(N):
    x, y = x_j[j]
    sx = np.float64(h[0]*x + h[1]*y + h[2])
    sy = np.float64(h[3]*x + h[4]*y + h[5])
    w = np.float64(h[6]*x + h[7]*y + h[8])
    jacobian[2*j] = np.array([x/w, y/w, 1/w, 0, 0, 0, -sx*x/w**2, -sx*y/w**2, -sx/w**2])
    jacobian[2*j + 1] = np.array([0, 0, 0, x/w, y/w, 1/w, -sy*x/w**2, -sy*y/w**2, -sy/w**2])

  return jacobian



#FUNCTION TO REFINE HOMOGRAPHIES

def refine_homographies(H, correspondence, skip=False):
  if skip:
    return H

  image_points = correspondence[0]
  object_points = correspondence[1]
  normalized_image_points = correspondence[2]
  normalized_object_points = correspondence[3]
  N_u = correspondence[4]
  N_x = correspondence[5]
  N_u_inv = correspondence[6]
  N_x_inv = correspondence[7]

  N = normalized_object_points.shape[0]
  X = object_points.flatten()
  Y = image_points.flatten()
  h = H.flatten()
  h_prime = opt.least_squares(fun=minimizer_func, x0=h, jac=jac_function, method="lm" , args=[X, Y, h, N], verbose=0)


  if h_prime.success:
    H =  h_prime.x.reshape(3, 3)
  H = H/H[2, 2]
  return H

#FORM V MATRIX

def v_pq(p, q, H):
  v = np.array([
    H[0, p]*H[0, q],
    H[0, p]*H[1, q] + H[1, p]*H[0, q],
    H[1, p]*H[1, q],
    H[2, p]*H[0, q] + H[0, p]*H[2, q],
    H[2, p]*H[1, q] + H[1, p]*H[2, q],
    H[2, p]*H[2, q]
    ])
  return v

#FUNCION TO GET INTRISNSIC PARAMETERS

def get_intrinsic_parameters(H_r):

  M = len(H_r)
  V = np.zeros((2*M, 6), np.float64)

  for i in range(M):
    H = H_r[i]
    V[2*i] = v_pq(p=0, q=1, H=H)
    V[2*i + 1] = np.subtract(v_pq(p=0, q=0, H=H), v_pq(p=1, q=1, H=H))

  u, s, vh = np.linalg.svd(V)
  b = vh[np.argmin(s)]

  vc = (b[1]*b[3] - b[0]*b[4])/(b[0]*b[2] - b[1]**2)
  l = b[5] - (b[3]**2 + vc*(b[1]*b[2] - b[0]*b[4]))/b[0]
  alpha = np.sqrt((l/b[0]))
  beta = np.sqrt(((l*b[0])/(b[0]*b[2] - b[1]**2)))
  gamma = -1*((b[1])*(alpha**2) *(beta/l))
  uc = (gamma*vc/beta) - (b[3]*(alpha**2)/l)

  A = np.array([
    [alpha, gamma, uc],
    [0, beta, vc],
    [0, 0, 1.0],
    ])

  return A

#FUNCTION TO CALCULATE THE INTRINSIC MATRIX

def calculate_K():
  
  path = os.getcwd()+"/DATA/CALLIBRATION"

  img_list = read_images(path)
  chessboard_correspondences = getChessboardCorners(img_list,False)
  chessboard_correspondences_normalized = normalize_points(chessboard_correspondences)
  

  H = []
  for correspondence in chessboard_correspondences_normalized:
    H.append(compute_view_based_homography(correspondence, reproj=0))

  H_r = []
  for i in range(len(H)):
    h_opt = refine_homographies(H[i], chessboard_correspondences_normalized[i], skip=False)
    H_r.append(h_opt)  

  K = get_intrinsic_parameters(H_r)
  return K