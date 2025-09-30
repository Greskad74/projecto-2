import cv2
import numpy as np

img = cv2.imread ('Car_Images_Dataset_Arabamcom/BMW/1/1_000.jpg')
imgray = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
imblur = cv2.GaussianBlur(imgray, (5,5), 1)
imcontorno = cv2.Canny(img, 170,170)

kernel = np.ones((5,5), np.uint8)
print(kernel)
dilatasion = cv2.dilate(imcontorno, kernel, iterations=1)
eroad = cv2.erode(dilatasion, kernel,iterations=1)

cv2.imshow("Escalado de grises", imgray )
cv2.imshow(" imblue", imblur)
cv2.imshow("contorno", imcontorno)
cv2.imshow(" eroad", eroad)
cv2.imshow ("imagen original",img)
cv2.imshow ('dilatasion', dilatasion)
cv2.waitKey(0)