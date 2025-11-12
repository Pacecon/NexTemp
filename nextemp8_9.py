import cv2, os, math
import numpy as np
from PIL import Image
from tkinter import Tk, filedialog
import io
import base64
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
from flask import Flask, render_template, request, session, jsonify
from flask_cors import CORS
from werkzeug.utils import secure_filename
from matplotlib.colors import ListedColormap

RUN_MODE = "batch"  # Change to "batch" for image Processing & "flask" for API server.

# Disable interactive mode
plt.ioff()
# Use 'Agg' backend for non-GUI rendering
plt.switch_backend('Agg')

app = Flask(__name__)
CORS(app, resources={r"/*": {"origins": "*"}})  # Enable CORS for all routes
app.secret_key = 'secret_key'  # Required for session management
UPLOAD_FOLDER = 'uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

# Find the angle of a sticker contour (used for rotation correction).
def getang(cnt):
    xc=[]; yc=[]
    for ele in cnt:
        xc.append(ele[0][0]); yc.append(ele[0][1])
    w=max(xc)-min(xc); h=max(yc)-min(yc)
    # print(cnt)
    if w>h:
        ycs=min(yc)
        xcs=xc[yc.index(ycs)]
        pt1=[xcs, ycs]
        xcs=max(xc)
        ycs=yc[xc.index(xcs)]
        pt2=[xcs, ycs]
    else:
        ycs=min(yc)
        xcs=xc[yc.index(ycs)]
        pt2=[xcs, ycs]
        xcs=min(xc)
        ycs=yc[xc.index(xcs)]
        pt1=[xcs, ycs]
    dx = pt2[0] - pt1[0]
    dy = pt2[1] - pt1[1]
    angle_rad = math.atan2(dy, dx)  # atan2 returns angle in radians
    angle_deg = math.degrees(angle_rad)
    return angle_deg,w,h

# Create a mask that highlights the yellow sticker region.
def getmask(image):
    labimg = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    labimg[:, :, 0] = 0
    labimg[:, :, 1] = 0

    lower_lab = np.array([0, 0, 180])  # LAB thresholds: b-channel between 180–210 (inclusive)
    upper_lab = np.array([0, 0, 210])
    maskc = cv2.inRange(labimg, lower_lab, upper_lab)
    return maskc

# Group nearby detected centroids (avoid double-counting dots).
def filtered_contours(centx, centy, thresh):
    grpcntr=0; cnted=[]; centxs=[]; centys=[]
    for i in range(len(centx)):
        wgrp=1
        if i not in cnted:
            for j in range(i, len(centx)):
                if j not in cnted:
                    distval = np.linalg.norm(np.array([centx[i], centy[i]]) - np.array([centx[j], centy[j]]))
                    if distval<thresh:
                        wgrp+=1
                        cnted.append(j)
            grpcntr+=1
            centxs.append(centx[i]); centys.append(centy[i])
    return abs(len(centx)-grpcntr)

# Detect green dots in two masks (left and right box).
def getcount(mask1, mask2, img1, img2):
    greencntr=[]; idv=0
    for mask in [mask1,mask2]:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cntr=0; cx=[]; cy=[]
        imgl=[img1,img2]
        img=imgl[idv]
        for i, cnt in enumerate(contours):
            area = cv2.contourArea(cnt)
            perimeter = cv2.arcLength(cnt, True)

            # Avoid division by zero
            if perimeter == 0:
                continue
            # (circularity > 0.1)
            circularity = 4 * np.pi * area / (perimeter ** 2)
            if (circularity > 0.08) and (area>75) and (area<5500):
                if area>1400:
                    cntr+=2
                elif area>2700:
                    cntr+=3
                elif area>3700:
                    cntr+=4
                else:
                    pass
                M = cv2.moments(cnt)

                # Avoid division by zero
                if M["m00"] == 0:
                    continue

                # Centroid coordinates
                cvx=int(M["m10"] / M["m00"])
                cvy=int(M["m01"] / M["m00"])
                cx.append(cvx)
                cy.append(cvy)
                img = cv2.circle(img, (cvx, cvy), 5, (0, 0, 255), 3)
                # print(alist1, len(alist1))
        # delta = abs(cntr-len(cx))
        numlist=filtered_contours(cx, cy, 30)
        # greencntr+=numlist
        # greencntr+=delta
        greencntr.append(cntr+len(cx)-numlist)
        imgl[idv]=img
        idv+=1
    if greencntr[0]>2 and greencntr[1]>2 and max(greencntr)>15:
        fcntr=max([25+min(greencntr), sum(greencntr)])
    elif min(greencntr)<2 and max(greencntr)>1 and max(greencntr)<25:
        fcntr = max(greencntr)
    else:
        fcntr=sum(greencntr)
    return fcntr, imgl[0], imgl[1]

# -----------------------------------------------------------------------------
# is_blurry(image, threshold=100)
# Uses variance of the Laplacian (on grayscale) to estimate blur. Returns a
# boolean (True if blurry) and the variance value.
# -----------------------------------------------------------------------------
def is_blurry(image, threshold=100):
    """
    Checks if an image is blurry using the Laplacian Variance method.
    :param image: Input image (BGR format)
    :param threshold: Blur threshold (higher = more sensitive)
    :return: (True if blurry, Laplacian variance value)
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    variance = laplacian.var()
    # print(variance)
    return variance < threshold, variance

# -----------------------------------------------------------------------------
# detect_specular_reflection(image)
# Detects glare/specular highlights in HSV space, merges small bright blobs,
# and returns a binary mask of reflective regions.
# NOTE (OpenCV HSV ranges): H ∈ [0,179], S ∈ [0,255], V ∈ [0,255].
# Here inRange((0,0,235) to (180,60,255)) selects very bright pixels with low S.
# -----------------------------------------------------------------------------
def detect_specular_reflection(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)

    # ✅ Slightly more tolerant thresholds
    #mask = cv2.inRange(hsv, (0, 0, 220), (180, 85, 255))  # S < 80, V > 230
    mask = cv2.inRange(hsv, (0, 0, 235), (180, 60, 255))  # HSV thresholds: H∈[0,180), S∈[0,60], V∈[235,255]

    # ✅ Better kernel for glare blob merging
    kernel = np.ones((3, 3), np.uint8) # it was 5 before
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
    mask = cv2.dilate(mask, kernel, iterations=1)

    # ✅ Allow smaller glare patches (≥ 80px instead of 200px)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    final_mask = np.zeros_like(mask)

    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if area > 200:  # reduced threshold to detect more valid glare // was 30
            final_mask[labels == i] = 255

    return final_mask

# -----------------------------------------------------------------------------
# checkfarness(ho, wo, sticker_area)
# Compares the detected sticker area against the whole image area to infer if
# the camera was too far from the subject. Returns "too_far" or "proper".
# -----------------------------------------------------------------------------
def checkfarness(ho, wo, sticker_area):
    # ✅ CHECK IF IMAGE IS TOO FAR
    image_area = ho * wo
    area_ratio = sticker_area / image_area

    if area_ratio < 0.01:
        print(f"❌ Image too far! Sticker too small ({area_ratio*100:.2f}%).")
        return "too_far"
    else:
        return "proper"

# -----------------------------------------------------------------------------
# Extract sticker subregions and count dots.
# Given a (possibly rotated) image, crops expected sticker subregions, builds
# LAB masks to find green-ish dots, counts them robustly, derives the
# temperature, and composes a side-by-side visualization.
#
# NOTE (OpenCV LAB ranges): L ∈ [0,255], a ∈ [0,255], b ∈ [0,255].
# lower_lab=[0,80,130], upper_lab=[0,116,160] means b ∈ [130,160] with
# L=0 and a left as-is but then zeroed (ignored) in processing.
# -----------------------------------------------------------------------------
def getinfo(rotated, reflection_ratio, appstr, image):   
    maskc=getmask(rotated)
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(maskc)
    alist=[]

    for i in range(1, num_labels):
        alist.append(stats[i, cv2.CC_STAT_AREA])
    idx=alist.index(max(alist))+1

    xmin = stats[idx, cv2.CC_STAT_LEFT]
    ymin = stats[idx, cv2.CC_STAT_TOP]
    width = stats[idx, cv2.CC_STAT_WIDTH]
    height = stats[idx, cv2.CC_STAT_HEIGHT]
    xmax=xmin+width; ymax=ymin+height

    contours, _ = cv2.findContours(maskc, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    arealist=[]
    for cnt in contours:
        arealist.append(cv2.contourArea(cnt))

    (h, w) = rotated.shape[:2]
    center = (w // 2, h // 2)
    idxx=arealist.index(max(arealist))
    selcnt=contours[idxx]
    # print('Angle:', anglerot, selb)

    M = cv2.moments(selcnt)
    if M["m00"] != 0:
        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])
        # rotated = cv2.circle(rotated, (cx, cy), 5, (0, 0, 255), -1)
    else:
        cx=cy=0

    # 267 0.3408 0.8202 1 1.5094
    # if abs(cx-xmin)<abs(xmax-cx)+4:
    fg1=fg2=True
    try:
        img1=rotated[round(ymax-0.783*height):ymax, round(width*0.3408+xmin):round(width*0.8202+xmin)]
        img2=rotated[ymin:ymax, width+xmin:round(width*1.5094+xmin)]
    except:
        fg1=False
    # else:
    # print('$$$$$$$$$',cx,xmin,xmax)
    try:
        img3=rotated[ymin:round(ymin+height*0.783), round(xmax-width*0.8202):round(xmax-width*0.3408)]
        img4=rotated[ymin:ymax, round(xmax-width*1.5094):xmax-width]
    except:
        fg2=False
    # rotated = cv2.circle(rotated, (cx, cy), 5, (0, 0, 255), -1)
    # print(xmax-width*0.3408, xmax-width*0.8202, xmax-width*1.5094)
    # cv2.imshow("image1", cv2.resize(img3, (250,250)))
    # cv2.imshow("image2", cv2.resize(img4, (250,250)))
    # cv2.imshow("image3", maskc)
    # cv2.waitKey(0)
    # cv2.destroyAllWindows()

    mask1 = mask2 = mask3 = mask4 =np.zeros((250, 250), dtype = np.uint8)
    # try:
    #     img1 = cv2.resize(img1, (250, 250))
    #     img2 = cv2.resize(img2, (250, 250))
    #     img3 = cv2.resize(img3, (250, 250))
    #     img4 = cv2.resize(img4, (250, 250))
    # except cv2.error as e:
        # print("#########", img1.size, img2.size, img3.size, img4.size)
    #     print(f"Skipping image due to resize failure: {e}")

    # if reflection_ratio < 15.0 and appstr=="":
    # lower_lab = np.array([0, 95, 0])
    # upper_lab = np.array([0, 122, 0])
    # NOTE (LAB ranges): L,a,b ∈ [0,255]; this keeps b in [130,160] for green-ish dots.
    lower_lab = np.array([0, 80, 130])
    upper_lab = np.array([0, 116, 160])
    if img1.size>0:
        img1 = cv2.resize(img1, (250, 250))
        labimg = cv2.cvtColor(img1, cv2.COLOR_BGR2LAB)
        labimg[:, :, 0] = 0
        # labimg[:, :, 2] = 0
        mask1 = cv2.inRange(labimg, lower_lab, upper_lab)

    if img2.size>0:
        img2 = cv2.resize(img2, (250, 250))
        labimg = cv2.cvtColor(img2, cv2.COLOR_BGR2LAB)
        labimg[:, :, 0] = 0
        # labimg[:, :, 2] = 0
        mask2 = cv2.inRange(labimg, lower_lab, upper_lab)

    if img3.size>0:
        img3 = cv2.resize(img3, (250, 250))
        labimg = cv2.cvtColor(img3, cv2.COLOR_BGR2LAB)
        labimg[:, :, 0] = 0
        # labimg[:, :, 2] = 0
        mask3 = cv2.inRange(labimg, lower_lab, upper_lab)

    if img4.size>0:
        img4 = cv2.resize(img4, (250, 250))
        labimg = cv2.cvtColor(img4, cv2.COLOR_BGR2LAB)
        labimg[:, :, 0] = 0
        # labimg[:, :, 2] = 0
        mask4 = cv2.inRange(labimg, lower_lab, upper_lab)

    # cv2.imshow("image1", mask3)
    # cv2.imshow("image2", mask4)
    # cv2.waitKey(0)
    # cv2.destroyAllWindows()
    cntr1=cntr2=0
    if img1.size>0 and img2.size>0:
        cntr1, imgm1, imgm2=getcount(mask1,mask2,img1,img2)
    else:
        cntr1=0
        fg1=False
    if img3.size>0 and img4.size>0:
        cntr2, imgm3, imgm4=getcount(mask3,mask4,img3,img4)
    else:
        cntr2=0
        fg2=False

    if fg1 and fg2:
        if cntr1>cntr2:
            fg2=False
        else:
            fg1=False
        green_cntr=max([cntr1, cntr2])
    elif fg2 and not fg1:
        green_cntr = cntr2
    else:
        green_cntr = cntr1

    tempout=round(104.8-green_cntr*0.2,1)
    # 22990 7695 9936

    # image = cv2.imread(f"sticker2_ip/{fl}")
    h,w=image.shape[:2]
    # Combine original image and mask side by side
    if fg1:
        mask1 = cv2.resize(mask1, (250, 250))
        mask2 = cv2.resize(mask2, (250, 250))
        mask_concat1 = cv2.vconcat([mask1, mask2])
        # print("#######size", imgm1.shape, imgm2.shape)
        concat1 = cv2.vconcat([imgm1, imgm2])
        combined_output = cv2.hconcat([cv2.resize(image, (500,500)), concat1, cv2.cvtColor(mask_concat1, cv2.COLOR_GRAY2BGR)])
    elif fg2:
        mask3 = cv2.resize(mask3, (250, 250))
        mask4 = cv2.resize(mask4, (250, 250))
        mask_concat2 = cv2.vconcat([mask3, mask4])
        # print("#######size", imgm3.shape, imgm4.shape)
        concat2 = cv2.vconcat([imgm3, imgm4])
        combined_output = cv2.hconcat([cv2.resize(image, (500,500)), concat2, cv2.cvtColor(mask_concat2, cv2.COLOR_GRAY2BGR)])
    else:
        combined_output = cv2.resize(image, (500,500))
    return combined_output, tempout

# -----------------------------------------------------------------------------
# Main pipeline that uses all above functions.
# Main pipeline: resizes input, checks darkness & blur, detects reflections,
# estimates sticker orientation, runs dot counting via getinfo() on two
# rotations, selects the best result, overlays the temperature text, and
# returns a JSON-serializable dict including a base64 image preview.
# NOTE (BGR color for text): font_color=(130,30,219) where each B,G,R ∈ [0,255].
# -----------------------------------------------------------------------------
def run_temperature_analysis(image):
    # image = cv2.imread(os.path.join(folder_path, fl))
    h,w=image.shape[:2]
    ho=h;wo=w
    image=cv2.resize(image, (round(w/h*800), 800))

    labimg = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l,a,b = cv2.split(labimg)
    lvald = len(l[(l<50) & (l>20)])*100/h/w
    lvall = len(l[l>200])*100/h/w
    if lvald>30 and lvall<5:
        appstr="Dark room"
    else:
        appstr=""

    is_blur, blur_value = is_blurry(image, threshold=5)
    if is_blur:
        blur_msg = f"Blurry (Level: {blur_value:.2f})"
        print(f"⚠️ {blur_msg}")
        return {
        "temperature": "N/A",
        "error": "Image is too blurry. Retake image.",
        "blur": blur_msg,
        "image_base64": ""
        }   
    else:
        blur_msg = f"Clear (Level: {blur_value:.2f})"
        print(f"✅ {blur_msg}")

    mask = detect_specular_reflection(image)
    reflection_pixels = np.sum(mask == 255)
    total_pixels = mask.size
    reflection_ratio = round(reflection_pixels / total_pixels*100,1)

    maskc=getmask(image)
    contours, _ = cv2.findContours(maskc, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    angle=[]; arealist=[]
    for cnt in contours:
        try:
            angle.append(cv2.fitEllipse(cnt)[2])
            arealist.append(cv2.contourArea(cnt))
        except:
            angle.append(0)
            arealist.append(0)
            continue
    # print(angle[arealist.index(max(arealist))], arealist, len(contours))

    (h, w) = image.shape[:2]
    center = (w // 2, h // 2)
    idxx=arealist.index(max(arealist))
    selcnt=contours[idxx]
    selb = angle[idxx]
    sela,wd,ht = getang(selcnt)

    anglerot1 = -90 + selb
    anglerot2 = -(-90 + selb)
    # anglerot=sela

    scale = 1.0
    rotated1 = cv2.warpAffine(image, cv2.getRotationMatrix2D(center, anglerot1, scale), (w, h))
    rotated2 = cv2.warpAffine(image, cv2.getRotationMatrix2D(center, anglerot2, scale), (w, h))
    #farness
    near_status = checkfarness(h,w, max(arealist))
    if near_status == "too_far":
        print("⚠️ Skipping: Image taken from too far.")
        return {
            "temperature": "N/A",
            "error": "Image taken from too far. Retake image.",
            "blur": blur_msg,
            "image_base64": "",
            "log": "Image too far"
        }

    if near_status is False:
        print("⚠️ Skipping: Next Temp not detected.")
        return {
            "temperature": "N/A",
            "error": "Next Temp not detected",
            "blur": blur_msg,
            "image_base64": "",
            "log": "Next Temp not detected"
        }
    
    combined_output, tempout = getinfo(rotated1, reflection_ratio, appstr, image)
    combined_output2, tempout2 = getinfo(rotated2, reflection_ratio, appstr, image)

    if tempout2<tempout:
        combined_output=combined_output2
        tempout=tempout2
    if tempout<96.0:
        final_temp="Below 96.0"
    else:
        final_temp=str(tempout)
    print(final_temp)

    font = cv2.FONT_HERSHEY_COMPLEX
    font_scale = 1
    font_color = (130, 30, 219)  # BGR tuple; each channel ∈ [0,255]
    thickness = 2
    combined_output = cv2.putText(combined_output, f"Temperature:{final_temp}", (int(w/20), int(h/12)), font, font_scale, font_color, thickness)

    # Encode to PNG
    _, img_encoded = cv2.imencode('.png', combined_output)
    img_bytes = img_encoded.tobytes()
    img_base64 = base64.b64encode(img_bytes).decode('utf-8')
    reflection_msg = ""
    
    if appstr!="":
        print(f"⚠️ Dark image detected! Retake image. ({lvald:.2f}% of image)")
        reflection_msg = f"Darkness detected ({lvald:.2f}%)"

    if reflection_ratio>25: # was 15
        print(f"⚠️ Reflection detected! Retake image. ({reflection_ratio:.2f}% of image)")
        reflection_msg = f"Reflection detected ({reflection_ratio:.2f}%)"
        
    return {
    "temperature": final_temp,
    "error": reflection_msg,
    "blur": blur_msg,
    "image_base64": img_base64
    }

# -----------------------------------------------------------------------------
# Flask route: index()
# Handles POST / : saves uploaded file, reads it with OpenCV, runs the analysis,
# and returns JSON with temperature, error/blur notes, and base64 output image.
# -----------------------------------------------------------------------------
@app.route('/', methods=['POST'])
def index():
    if 'file' not in request.files or not request.files['file']:
        return jsonify({'error': 'No file uploaded'}), 400

    file = request.files['file']
    filename = secure_filename(file.filename)
    file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(file_path)
    image = cv2.imread(file_path)
    
    if image is None:
        return jsonify({'error': 'Could not read image'}), 400

    result = run_temperature_analysis(image)
    return jsonify(result)

# -----------------------------------------------------------------------------
# Flask route: ping()
# Simple health check endpoint for liveness/readiness probes.
# -----------------------------------------------------------------------------
@app.route('/ping', methods=['GET'])
def ping():
    return jsonify({'status': 'running', 'message': 'Server is up'}), 200

if __name__ == '__main__':
    if RUN_MODE == "flask":
        app.run(host='0.0.0.0', port=5003, debug=True, threaded=True)

    elif RUN_MODE == "batch":
        Tk().withdraw()
        rawp = filedialog.askdirectory(title="Select Folder with Images")
        #allf = os.listdir(rawp)
        supported_ext = ('.png', '.jpg', '.jpeg', '.bmp', '.BMP')
        allf = [f for f in os.listdir(rawp) if f.lower().endswith(supported_ext)]

        for fl in allf:
            pathin = os.path.join(rawp, fl)
            image = cv2.imread(pathin)
            if image is None:
                print(f"Skipping {fl} (could not read image)")
                continue

            result = run_temperature_analysis(image)

            # ✅ Skip and notify if Next Temp not detected
            if 'Next Temp not detected' in result.get('log', ''):
                print(f"{fl} ⚠️ Next Temp not detected. Retake image.")
                continue

            # ✅ Skip and notify if too much reflection
            if result is None or 'Reflection detected' in result.get('error', ''):
                print(f"{fl} ⚠️ Image is reflective. Retake image.")
                continue

            # ✅ Log result
            print(f"{fl} ➤ Temp: {result['temperature']} | Error: {result['error']} | Blur: {result['blur']}")

            # ✅ Save output image
            img_output_path = os.path.join("outputs", f"{os.path.splitext(fl)[0]}_output.png")
            if not os.path.exists("outputs"):
                os.makedirs("outputs")

            # print("#########################", result["image_base64"])
            if result["image_base64"] != "":
                with open(img_output_path, "wb") as f:
                    f.write(base64.b64decode(result["image_base64"]))
