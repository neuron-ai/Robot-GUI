#!/usr/bin/env python3
"""Barcode decoding and product lookup module."""

import cv2
import numpy as np
from pyzbar.pyzbar import decode as decode_barcode


PRODUCT_DATABASE = {
    '8906017290064': {
        'name': 'Bisleri Packaged Drinking Water',
        'brand': 'Bisleri',
        'quantity': '2 L × 1 bottle',
        'price': 30.0,
    },
    '8906017290088': {
        'name': 'Bisleri Packaged Drinking Water',
        'brand': 'Bisleri',
        'quantity': '2 L × 1 bottle',
        'price': 30.0,
    },
}


class BarcodeProcessor:
    """Decode barcodes and resolve them to product information."""

    def __init__(self, product_database=None):
        self.product_database = product_database or PRODUCT_DATABASE

    @staticmethod
    def decode_image(image_bytes):
        image = cv2.imdecode(
            np.frombuffer(image_bytes, dtype=np.uint8),
            cv2.IMREAD_COLOR,
        )
        if image is None:
            return None, None

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        variants = [
            ('original', image),
            ('grayscale', gray),
            ('2x enlarged', cv2.resize(gray, None, fx=2.0, fy=2.0,
                                       interpolation=cv2.INTER_CUBIC)),
            ('4x enlarged', cv2.resize(gray, None, fx=4.0, fy=4.0,
                                       interpolation=cv2.INTER_CUBIC)),
        ]

        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        variants.append(('enhanced contrast', enhanced))

        _, otsu = cv2.threshold(
            enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        variants.append(('Otsu threshold', otsu))

        adaptive = cv2.adaptiveThreshold(
            enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 31, 5,
        )
        variants.append(('adaptive threshold', adaptive))

        h, w = gray.shape[:2]
        center = (w / 2.0, h / 2.0)
        for angle in (-5, 5, 90, -90):
            matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
            rotated = cv2.warpAffine(
                gray, matrix, (w, h), flags=cv2.INTER_CUBIC,
                borderMode=cv2.BORDER_REPLICATE,
            )
            variants.append((f'rotated {angle} degrees', rotated))

        for _, variant in variants:
            try:
                results = decode_barcode(variant)
            except Exception:
                continue
            for result in results:
                try:
                    value = result.data.decode('utf-8').strip()
                except Exception:
                    continue
                if value:
                    return value, result.type

        return None, None

    def lookup(self, barcode):
        return self.product_database.get(str(barcode).strip())

    def process(self, barcode, source='live camera'):
        value = str(barcode).strip()
        return {
            'barcode': value,
            'type': 'live',
            'product': self.lookup(value),
            'source': source,
        }

    def scan_uploaded_image(self, image_bytes):
        value, barcode_type = self.decode_image(image_bytes)
        if not value:
            return {
                'barcode': None,
                'type': None,
                'product': None,
                'source': 'uploaded image',
            }
        return {
            'barcode': value,
            'type': barcode_type,
            'product': self.lookup(value),
            'source': 'uploaded image',
        }
