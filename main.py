import cv2
import numpy as np
import imutils


# --- HELPER 1: PERSPECTIVE TRANSFORM (Fixing Rotation) ---
def order_points(pts):
    # Initializes a list of coordinates: top-left, top-right, bottom-right, bottom-left
    rect = np.zeros((4, 2), dtype="float32")

    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]  # Top-left has smallest sum
    rect[2] = pts[np.argmax(s)]  # Bottom-right has largest sum

    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]  # Top-right has smallest difference
    rect[3] = pts[np.argmax(diff)]  # Bottom-left has largest difference

    return rect


def four_point_transform(image, pts):
    # 1. Obtain a consistent order of the points
    rect = order_points(pts)
    (tl, tr, br, bl) = rect

    # 2. Calculate the width of the new image
    widthA = np.sqrt(((br[0] - bl[0]) ** 2) + ((br[1] - bl[1]) ** 2))
    widthB = np.sqrt(((tr[0] - tl[0]) ** 2) + ((tr[1] - tl[1]) ** 2))
    maxWidth = max(int(widthA), int(widthB))

    # 3. Calculate the height of the new image
    heightA = np.sqrt(((tr[0] - br[0]) ** 2) + ((tr[1] - br[1]) ** 2))
    heightB = np.sqrt(((tl[0] - bl[0]) ** 2) + ((tl[1] - bl[1]) ** 2))
    maxHeight = max(int(heightA), int(heightB))

    # 4. Construct destination points for the "Bird's Eye View"
    dst = np.array([
        [0, 0],
        [maxWidth - 1, 0],
        [maxWidth - 1, maxHeight - 1],
        [0, maxHeight - 1]], dtype="float32")

    # 5. Apply the perspective transform matrix
    M = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(image, M, (maxWidth, maxHeight))
    return warped


# --- MAIN LOGIC ---
def process_credit_card(image_path):
    # ---------------------------------------------------------
    # STEP 1: DETECT THE CARD (FIND THE CONTOUR)
    # ---------------------------------------------------------
    image = cv2.imread(image_path)
    image = imutils.resize(image, width=600)  # Resize for speed
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Blur to remove texture noise, then find edges
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edged = cv2.Canny(blurred, 75, 200)

    # Find contours
    cnts = cv2.findContours(edged.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = imutils.grab_contours(cnts)
    cnts = sorted(cnts, key=cv2.contourArea, reverse=True)

    cardCnt = None

    # Loop over contours to find the card (Look for a rectangle)
    for c in cnts:
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)

        # If it has 4 points, it's likely our card
        if len(approx) == 4:
            cardCnt = approx
            break

    if cardCnt is None:
        print("Could not find card contour.")
        return

    # ---------------------------------------------------------
    # STEP 2: CROP & WARP (FIX ROTATION)
    # ---------------------------------------------------------
    # Flatten the card into a top-down view
    warped = four_point_transform(image, cardCnt.reshape(4, 2))

    # ---------------------------------------------------------
    # STEP 3: STANDARDIZE SIZE
    # ---------------------------------------------------------
    # Resize the isolated card to a fixed width (e.g., 300px)
    # This ensures our Kernel sizes for Sobel always work perfectly.
    warped = imutils.resize(warped, width=300)
    warped_gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)

    # ---------------------------------------------------------
    # STEP 4: FIND THE DATA (DIGIT BLOCKS)
    # ---------------------------------------------------------
    # A. Morphological Top-Hat (Highlight light text on dark bg)
    rectKernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 3))
    tophat = cv2.morphologyEx(warped_gray, cv2.MORPH_TOPHAT, rectKernel)

    # B. Sobel Gradient (Find vertical edges)
    gradX = cv2.Sobel(tophat, ddepth=cv2.CV_32F, dx=1, dy=0, ksize=-1)
    gradX = np.absolute(gradX)
    (minVal, maxVal) = (np.min(gradX), np.max(gradX))
    gradX = (255 * ((gradX - minVal) / (maxVal - minVal)))
    gradX = gradX.astype("uint8")

    # C. Morphological Closing (Connect the gaps)
    # First closing: connect local digits
    gradX = cv2.morphologyEx(gradX, cv2.MORPH_CLOSE, rectKernel)
    # Threshold: Binarize
    thresh = cv2.threshold(gradX, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
    # Second closing: Fill holes
    sqKernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, sqKernel)

    # ---------------------------------------------------------
    # STEP 5: VISUALIZE THE FOUND DATA
    # ---------------------------------------------------------
    # Find contours of the white blocks in our thresholded image
    cnts = cv2.findContours(thresh.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnts = imutils.grab_contours(cnts)

    # Draw boxes on the original warped image
    display_image = warped.copy()

    for c in cnts:
        # Compute the bounding box of the contour
        (x, y, w, h) = cv2.boundingRect(c)
        ar = w / float(h)

        # FILTERING:
        # Credit card number groups have a specific aspect ratio (width > height).
        # Typically between 2.5 and 4.0 for groups of 4 digits.
        # We also filter by size to ignore noise.
        if ar > 2.5 and ar < 4.0:
            if (w > 40 and w < 55) and (h > 10 and h < 20):
                # Draw a green rectangle around valid digit blocks
                cv2.rectangle(display_image, (x, y), (x + w, y + h), (0, 255, 0), 2)

    # Show results
    cv2.imshow("1. Original", image)
    cv2.imshow("2. Warped & Standardized", warped)
    cv2.imshow("3. Preprocessing (Mask)", thresh)
    cv2.imshow("4. Detected Data Regions", display_image)
    cv2.waitKey(0)


# Run the function
process_credit_card("card_700_front.jpg")