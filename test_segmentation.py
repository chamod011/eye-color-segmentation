"""Unit tests for iris segmentation modules."""

import unittest
import numpy as np
import cv2
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

from src.iris_segmentation import IrisSegmentation
from src.config import IRIS_COLOR_RANGES
from src.utils import resize_image, create_sample_image


class TestIrisSegmentation(unittest.TestCase):
    """Test cases for IrisSegmentation class."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.iris_seg = IrisSegmentation(IRIS_COLOR_RANGES)
        self.test_image = np.zeros((100, 100, 3), dtype=np.uint8)
    
    def test_segment_iris(self):
        """Test iris segmentation."""
        masks = self.iris_seg.segment_iris(self.test_image)
        self.assertIsInstance(masks, dict)
        self.assertGreater(len(masks), 0)
    
    def test_classify_iris_color(self):
        """Test iris color classification."""
        color, confidence = self.iris_seg.classify_iris_color(self.test_image)
        self.assertIsInstance(color, str)
        self.assertIsInstance(confidence, dict)
        self.assertGreaterEqual(sum(confidence.values()), 0)
    
    def test_get_iris_mask(self):
        """Test iris mask generation."""
        mask = self.iris_seg.get_iris_mask(self.test_image, (50, 50), 20)
        self.assertEqual(mask.shape, self.test_image.shape[:2])
        self.assertIn(mask.dtype, [np.uint8])
    
    def test_extract_iris_region(self):
        """Test iris region extraction."""
        iris_region = self.iris_seg.extract_iris_region(self.test_image, (50, 50), 20)
        self.assertEqual(iris_region.shape, self.test_image.shape)
    
    def test_refine_mask(self):
        """Test mask refinement."""
        mask = np.zeros((100, 100), dtype=np.uint8)
        cv2.circle(mask, (50, 50), 20, 255, -1)
        refined = self.iris_seg.refine_mask(mask)
        self.assertEqual(refined.shape, mask.shape)
        self.assertEqual(refined.dtype, np.uint8)


class TestColorRanges(unittest.TestCase):
    """Test color range configurations."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.color_ranges = IRIS_COLOR_RANGES
    
    def test_color_ranges_exist(self):
        """Test that color ranges are defined."""
        required_colors = ['brown', 'blue', 'green', 'hazel', 'gray']
        for color in required_colors:
            self.assertIn(color, self.color_ranges)
    
    def test_color_range_format(self):
        """Test color range format."""
        for color_name, ranges in self.color_ranges.items():
            self.assertIn('lower', ranges)
            self.assertIn('saturation', ranges)
            self.assertIn('value', ranges)
            
            self.assertEqual(len(ranges['lower']), 2)
            self.assertEqual(len(ranges['saturation']), 2)
            self.assertEqual(len(ranges['value']), 2)
    
    def test_color_range_values(self):
        """Test color range values are valid."""
        for color_name, ranges in self.color_ranges.items():
            lower_h, upper_h = ranges['lower']
            lower_s, upper_s = ranges['saturation']
            lower_v, upper_v = ranges['value']
            
            # Hue: 0-180 (OpenCV)
            self.assertGreaterEqual(lower_h, 0)
            self.assertLessEqual(upper_h, 180)
            
            # Saturation: 0-255
            self.assertGreaterEqual(lower_s, 0)
            self.assertLessEqual(upper_s, 255)
            
            # Value: 0-255
            self.assertGreaterEqual(lower_v, 0)
            self.assertLessEqual(upper_v, 255)


class TestImageUtils(unittest.TestCase):
    """Test image utility functions."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.test_image = np.zeros((100, 100, 3), dtype=np.uint8)
    
    def test_resize_image_with_width(self):
        """Test image resizing with width."""
        resized = resize_image(self.test_image, width=50)
        self.assertEqual(resized.shape[1], 50)
    
    def test_resize_image_with_height(self):
        """Test image resizing with height."""
        resized = resize_image(self.test_image, height=50)
        self.assertEqual(resized.shape[0], 50)


if __name__ == '__main__':
    unittest.main()
