class SettingsManager:
    @staticmethod
    def load_defaults():
        return {
            'crop_enabled': True,
            'crop_method': 'standard',
            'crop_use_canny': False,
            'crop_blur': 5,
            'margin_top': 0,
            'margin_bottom': 0,
            'margin_left': 0,
            'margin_right': 0,
            'deskew_enabled': True,
            'deskew_method': 'contour',
            'crop_first': False,
            'rotation_angle': 0.0,
            'lighten_enabled': True,
            'lighten_method': 'gamma',
            'lighten_intensity': 1.5,
            'denoise_enabled': False,
            'denoise_strength': 50,
            'sharpen_enabled': False,
            'sharpen_amount': 15,
            'auto_contrast_enabled': False,
            'binarize_enabled': False,
        }