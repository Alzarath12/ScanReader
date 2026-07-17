import cv2
import numpy as np

class ImageProcessor:
    # ===================== ПОВОРОТ =====================
    @staticmethod
    def rotate_arbitrary(img, angle):
        if img is None or angle == 0:
            return img
        h, w = img.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        cos = np.abs(M[0, 0])
        sin = np.abs(M[0, 1])
        new_w = int((h * sin) + (w * cos))
        new_h = int((h * cos) + (w * sin))
        M[0, 2] += (new_w / 2) - center[0]
        M[1, 2] += (new_h / 2) - center[1]
        return cv2.warpAffine(img, M, (new_w, new_h), borderMode=cv2.BORDER_CONSTANT, borderValue=(255,255,255))

    # ===================== ВЫПРЯМЛЕНИЕ =====================
    @staticmethod
    def deskew_contour(img):
        if img is None:
            return None
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        coords = np.column_stack(np.where(gray > 0))
        if len(coords) < 10:
            return img
        angle = cv2.minAreaRect(coords)[-1]
        if angle < -45:
            angle = -(90 + angle)
        else:
            angle = -angle
        if abs(angle) < 0.5:
            return img
        return ImageProcessor.rotate_arbitrary(img, angle)

    @staticmethod
    def deskew_lines(img, min_line_length=100, max_line_gap=10):
        if img is None:
            return None
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                       cv2.THRESH_BINARY_INV, 15, 2)
        lines = cv2.HoughLinesP(thresh, 1, np.pi/180, threshold=100,
                                minLineLength=min_line_length, maxLineGap=max_line_gap)
        if lines is None or len(lines) < 3:
            return ImageProcessor.deskew_contour(img)
        angles = []
        for line in lines:
            if isinstance(line, np.ndarray) and len(line) == 1:
                coords = line[0]
            else:
                coords = line
            if len(coords) != 4:
                continue
            x1, y1, x2, y2 = coords
            angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))
            if abs(angle) < 45:
                angles.append(angle)
        if not angles:
            return ImageProcessor.deskew_contour(img)
        median_angle = np.median(angles)
        if abs(median_angle) < 0.3:
            return img
        return ImageProcessor.rotate_arbitrary(img, -median_angle)

    @staticmethod
    def deskew(img, method='contour'):
        if method == 'lines':
            return ImageProcessor.deskew_lines(img)
        else:
            return ImageProcessor.deskew_contour(img)

    # ===================== ОБРЕЗКА =====================
    @staticmethod
    def _apply_margins(bbox, margins, img_shape):
        x, y, w, h = bbox
        top = margins.get('top', 0)
        bottom = margins.get('bottom', 0)
        left = margins.get('left', 0)
        right = margins.get('right', 0)

        new_x = max(0, x - left)
        new_y = max(0, y - top)
        new_w = min(img_shape[1] - new_x, w + left + right)
        new_h = min(img_shape[0] - new_y, h + top + bottom)
        return (new_x, new_y, new_w, new_h)

    @staticmethod
    def auto_crop_standard(img, margins):
        if img is None:
            return None
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return img
        largest = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(largest)
        x, y, w, h = ImageProcessor._apply_margins((x, y, w, h), margins, img.shape)
        return img[y:y+h, x:x+w]

    @staticmethod
    def auto_crop_adaptive(img, margins):
        if img is None:
            return None
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        thresh = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                       cv2.THRESH_BINARY_INV, 25, 10)
        kernel = np.ones((3, 3), np.uint8)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=1)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return img
        area_thresh = 0.05 * img.shape[0] * img.shape[1]
        valid = [c for c in contours if cv2.contourArea(c) > area_thresh]
        if not valid:
            return img
        largest = max(valid, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(largest)
        x, y, w, h = ImageProcessor._apply_margins((x, y, w, h), margins, img.shape)
        return img[y:y+h, x:x+w]

    @staticmethod
    def auto_crop_perspective(img, margins):
        if img is None:
            return None
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return img
        largest = max(contours, key=cv2.contourArea)
        peri = cv2.arcLength(largest, True)
        approx = cv2.approxPolyDP(largest, 0.02 * peri, True)

        if len(approx) == 4:
            pts = approx.reshape(4, 2)
            rect = np.zeros((4, 2), dtype="float32")
            s = pts.sum(axis=1)
            rect[0] = pts[np.argmin(s)]
            rect[2] = pts[np.argmax(s)]
            diff = np.diff(pts, axis=1)
            rect[1] = pts[np.argmin(diff)]
            rect[3] = pts[np.argmax(diff)]

            (tl, tr, br, bl) = rect
            widthA = np.linalg.norm(br - bl)
            widthB = np.linalg.norm(tr - tl)
            maxWidth = max(int(widthA), int(widthB))
            heightA = np.linalg.norm(tr - br)
            heightB = np.linalg.norm(tl - bl)
            maxHeight = max(int(heightA), int(heightB))

            dst = np.array([
                [0, 0],
                [maxWidth - 1, 0],
                [maxWidth - 1, maxHeight - 1],
                [0, maxHeight - 1]], dtype="float32")

            M = cv2.getPerspectiveTransform(rect, dst)
            warped = cv2.warpPerspective(img, M, (maxWidth, maxHeight))

            x, y, w, h = 0, 0, maxWidth, maxHeight
            x, y, w, h = ImageProcessor._apply_margins((x, y, w, h), margins, (maxHeight, maxWidth))
            return warped[y:y+h, x:x+w]
        else:
            x, y, w, h = cv2.boundingRect(largest)
            x, y, w, h = ImageProcessor._apply_margins((x, y, w, h), margins, img.shape)
            return img[y:y+h, x:x+w]

    @staticmethod
    def auto_crop_canny(img, margins, blur_kernel=5):
        if img is None:
            return None
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if blur_kernel % 2 == 0:
            blur_kernel += 1
        blurred = cv2.GaussianBlur(gray, (blur_kernel, blur_kernel), 0)
        edges = cv2.Canny(blurred, 50, 150)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return img
        largest = max(contours, key=cv2.contourArea)
        peri = cv2.arcLength(largest, True)
        approx = cv2.approxPolyDP(largest, 0.02 * peri, True)
        if len(approx) == 4:
            pts = approx.reshape(4, 2)
            rect = np.zeros((4, 2), dtype="float32")
            s = pts.sum(axis=1)
            rect[0] = pts[np.argmin(s)]
            rect[2] = pts[np.argmax(s)]
            diff = np.diff(pts, axis=1)
            rect[1] = pts[np.argmin(diff)]
            rect[3] = pts[np.argmax(diff)]

            (tl, tr, br, bl) = rect
            widthA = np.linalg.norm(br - bl)
            widthB = np.linalg.norm(tr - tl)
            maxWidth = max(int(widthA), int(widthB))
            heightA = np.linalg.norm(tr - br)
            heightB = np.linalg.norm(tl - bl)
            maxHeight = max(int(heightA), int(heightB))

            dst = np.array([
                [0, 0],
                [maxWidth - 1, 0],
                [maxWidth - 1, maxHeight - 1],
                [0, maxHeight - 1]], dtype="float32")

            M = cv2.getPerspectiveTransform(rect, dst)
            warped = cv2.warpPerspective(img, M, (maxWidth, maxHeight))

            x, y, w, h = 0, 0, maxWidth, maxHeight
            x, y, w, h = ImageProcessor._apply_margins((x, y, w, h), margins, (maxHeight, maxWidth))
            return warped[y:y+h, x:x+w]
        else:
            x, y, w, h = cv2.boundingRect(largest)
            x, y, w, h = ImageProcessor._apply_margins((x, y, w, h), margins, img.shape)
            return img[y:y+h, x:x+w]

    @staticmethod
    def auto_crop(img, margins, method='standard', use_canny=False, blur_kernel=5):
        if use_canny:
            return ImageProcessor.auto_crop_canny(img, margins, blur_kernel)
        elif method == 'adaptive':
            return ImageProcessor.auto_crop_adaptive(img, margins)
        elif method == 'perspective':
            return ImageProcessor.auto_crop_perspective(img, margins)
        else:
            return ImageProcessor.auto_crop_standard(img, margins)

    # ===================== УЛУЧШЕНИЕ КАЧЕСТВА =====================
    @staticmethod
    def denoise(img, strength=50):
        if img is None:
            return None
        h = max(1, int(strength / 10))
        return cv2.fastNlMeansDenoisingColored(img, None, h, h, 7, 21)

    @staticmethod
    def sharpen(img, amount=1.5):
        if img is None or amount == 0:
            return img
        blurred = cv2.GaussianBlur(img, (0, 0), 1.0)
        return cv2.addWeighted(img, 1.0 + amount, blurred, -amount, 0)

    @staticmethod
    def auto_contrast(img):
        if img is None:
            return None
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
        hist_size = len(hist)
        accumulator = []
        accumulator.append(float(hist[0]))
        for index in range(1, hist_size):
            accumulator.append(accumulator[index-1] + float(hist[index]))
        maximum = accumulator[-1]
        clip_hist_percent = 1.0 * (maximum/100.0)
        clip_hist_percent /= 2.0
        minimum_gray = 0
        maximum_gray = 255
        for index in range(hist_size):
            if accumulator[index] > clip_hist_percent:
                minimum_gray = index
                break
        for index in range(hist_size-1, -1, -1):
            if accumulator[index] < (maximum - clip_hist_percent):
                maximum_gray = index
                break
        if minimum_gray >= maximum_gray:
            return img
        alpha = 255 / (maximum_gray - minimum_gray)
        beta = -minimum_gray * alpha
        return cv2.convertScaleAbs(img, alpha=alpha, beta=beta)

    @staticmethod
    def binarize(img):
        if img is None:
            return None
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)

    # ===================== ОСВЕТЛЕНИЕ =====================
    @staticmethod
    def gamma_correction(img, gamma=1.5):
        if img is None:
            return None
        inv_gamma = 1.0 / gamma
        table = np.array([(i / 255.0) ** inv_gamma * 255 for i in range(256)]).astype("uint8")
        return cv2.LUT(img, table)

    @staticmethod
    def clahe_lighten(img, clip_limit=2.0):
        if img is None:
            return None
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
        l_light = clahe.apply(l)
        lightened = cv2.merge((l_light, a, b))
        return cv2.cvtColor(lightened, cv2.COLOR_LAB2BGR)

    # ===================== ПОЛНЫЙ ЦИКЛ (с учётом crop_first) =====================
    @staticmethod
    def process_image(input_path, output_path, settings):
        img = cv2.imread(str(input_path))
        if img is None:
            return False

        # Извлекаем все параметры
        rotation_angle = settings.get('rotation_angle', 0.0)
        deskew_enabled = settings.get('deskew_enabled', False)
        deskew_method = settings.get('deskew_method', 'contour')
        crop_enabled = settings.get('crop_enabled', True)
        crop_method = settings.get('crop_method', 'standard')
        use_canny = settings.get('crop_use_canny', False)
        blur_kernel = settings.get('crop_blur', 5)
        margins = {
            'top': settings.get('margin_top', 0),
            'bottom': settings.get('margin_bottom', 0),
            'left': settings.get('margin_left', 0),
            'right': settings.get('margin_right', 0),
        }
        crop_first = settings.get('crop_first', False)

        # ---- Порядок операций синхронизирован с предпросмотром ----
        if crop_first:
            # 1. Сначала обрезка
            if crop_enabled:
                img = ImageProcessor.auto_crop(img, margins, crop_method, use_canny, blur_kernel)
            # 2. Потом поворот
            if rotation_angle != 0.0:
                img = ImageProcessor.rotate_arbitrary(img, rotation_angle)
            # 3. Потом выпрямление
            if deskew_enabled:
                img = ImageProcessor.deskew(img, deskew_method)
        else:
            # 1. Сначала поворот
            if rotation_angle != 0.0:
                img = ImageProcessor.rotate_arbitrary(img, rotation_angle)
            # 2. Потом выпрямление
            if deskew_enabled:
                img = ImageProcessor.deskew(img, deskew_method)
            # 3. Потом обрезка
            if crop_enabled:
                img = ImageProcessor.auto_crop(img, margins, crop_method, use_canny, blur_kernel)

        # ---- Улучшения качества (не зависят от порядка) ----
        if settings.get('denoise_enabled', False):
            img = ImageProcessor.denoise(img, settings.get('denoise_strength', 50))
        if settings.get('sharpen_enabled', False):
            img = ImageProcessor.sharpen(img, settings.get('sharpen_amount', 15) / 10.0)
        if settings.get('auto_contrast_enabled', False):
            img = ImageProcessor.auto_contrast(img)
        if settings.get('binarize_enabled', False):
            img = ImageProcessor.binarize(img)

        # ---- Осветление (в конце) ----
        if settings.get('lighten_enabled', False):
            method = settings.get('lighten_method', 'gamma')
            intensity = settings.get('lighten_intensity', 1.5)
            if method == 'gamma':
                img = ImageProcessor.gamma_correction(img, intensity)
            else:
                img = ImageProcessor.clahe_lighten(img, intensity)

        if img is not None:
            cv2.imwrite(str(output_path), img)
            return True
        return False