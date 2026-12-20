import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

try:
    import numpy as np
    import cv2 as cv
except ImportError:
    cv = None

if cv is not None:
    from ar_wordsearch.t1_input.experiment import noisy, motion_blur, psnr, uneven_light
    from ar_wordsearch.t1_input.preprocess import prepare, denoise, binarize, four_views
    from ar_wordsearch.t1_input.check_photos import evaluate
    from ar_wordsearch.t1_input.preview import preview, snapshot
    from ar_wordsearch.t3_words.search import load_board, load_words

ROOT = Path(__file__).resolve().parents[1]


@unittest.skipIf(cv is None, "Install OpenCV and NumPy for T1 tests")
class TestPreprocessing(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scene = ROOT / "example/scene.png"
        cls.frame = cv.imdecode(np.frombuffer(cls.scene.read_bytes(),np.uint8),1)

    def test_rounding_and_mapping(self):
        gray, (sx,sy) = prepare(self.frame[:517,:911],cv)
        self.assertAlmostEqual(gray.shape[1]*sx,911)
        self.assertAlmostEqual(gray.shape[0]*sy,517)
        self.assertEqual(prepare(self.frame[:100,:80],cv)[1],(1,1))
        with self.assertRaises(ValueError):
            prepare(self.frame,cv,0)

    def test_filters_and_thresholds(self):
        gray, _ = prepare(self.frame, cv)
        ref = gray.copy()
        for name in ['median','gaussian','bilateral']:
            result = denoise(gray, name)
            self.assertEqual(result.shape, gray.shape)
        for name in ['otsu','adaptive']:
            result = binarize(gray, name)
            self.assertEqual(set(np.unique(result)),{0,255})
        four_views(gray, cv)
        np.testing.assert_array_equal(gray, ref)

    def test_noise_and_metrics(self):
        gray, _ = prepare(self.frame, cv)
        for kind in ['gaussian_noise','salt_pepper']:
            x = noisy(gray,kind,11)
            np.testing.assert_array_equal(x,noisy(gray,kind,11))
            self.assertTrue(np.isfinite(psnr(gray,x)))
        self.assertEqual(psnr(gray,gray),float('inf'))
        self.assertAlmostEqual(psnr(np.array([0]),np.array([255])),0)
        self.assertTrue(np.all(uneven_light(gray)<=gray))
        self.assertLess(psnr(gray,motion_blur(gray,19)),psnr(gray,motion_blur(gray,5)))
        self.assertRaises(ValueError,motion_blur,gray,4)

    def test_raw_snapshots_and_local_scoring(self):
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            saved = snapshot(self.frame,cv,directory)
            np.testing.assert_array_equal(cv.imdecode(np.frombuffer(saved.read_bytes(),np.uint8),1),self.frame)
            snapshot(np.full_like(self.frame,220),cv,directory)
            (directory/"broken.png").write_bytes(b"")
            rows = evaluate(directory,load_board(ROOT/"example/grid.txt"),
                            load_words(ROOT/"words.txt"),directory/"table.csv")
            by_status = {r["status"]:r for r in rows}
            self.assertEqual(by_status['read']['correct'],64)
            self.assertEqual(by_status['no_grid']['correct'],0)
            self.assertIn('invalid_image',by_status)
            self.assertTrue((directory/'table.csv').is_file())

    def test_comparison_keys_and_no_automatic_save(self):
        shown = []
        with patch.object(cv,'imshow',side_effect=lambda name,img: shown.append(img.copy())), \
             patch.object(cv,'waitKey',side_effect=map(ord,'DdRq')), \
             patch.object(cv,'getWindowProperty',return_value=1), \
             patch.object(cv,'destroyAllWindows'), \
             patch('ar_wordsearch.t1_input.preview.snapshot') as save:
            preview(str(self.scene),True,load_words(ROOT/'words.txt'))
            save.assert_not_called()
        self.assertEqual(len(shown),4)
        self.assertNotEqual(shown[0].shape,shown[1].shape)
        self.assertEqual(shown[0].shape,shown[2].shape)
        self.assertEqual(shown[3].shape,self.frame.shape)
        self.assertGreater(cv.absdiff(shown[1][70:],shown[3][70:]).mean(),1)
