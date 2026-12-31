# -*- coding: utf-8 -*-
import numpy as np
import pytest
from ffsubsync.aligners import FailedToFindAlignmentException, FFTAligner, MaxScoreAligner


@pytest.mark.parametrize(
    "s1, s2, true_offset",
    [("111001", "11001", -1), ("1001", "1001", 0), ("10010", "01001", 1)],
)
def test_fft_alignment(s1, s2, true_offset):
    assert FFTAligner().fit_transform(s2, s1) == true_offset
    assert MaxScoreAligner(FFTAligner).fit_transform(s2, s1)[0][1] == true_offset
    assert MaxScoreAligner(FFTAligner()).fit_transform(s2, s1)[0][1] == true_offset


@pytest.mark.parametrize(
    "refstring, substring",
    [
        (np.array([]), np.array([1, 0, 1])),  # empty reference
        (np.array([1, 0, 1]), np.array([])),  # empty subtitles
        (np.array([]), np.array([])),  # both empty (would crash math.log)
    ],
)
def test_fft_alignment_rejects_empty_speech(refstring, substring):
    with pytest.raises(FailedToFindAlignmentException, match="empty speech data"):
        FFTAligner().fit(refstring, substring)


@pytest.mark.parametrize("num_samples", [2000, 3000, 4000, 6000, 9000])
def test_fft_alignment_max_offset_larger_than_input(num_samples):
    # the limit is well above the true offset, so it should never change the result
    rng = np.random.RandomState(0)
    true_offset = 200
    refstring = np.repeat(rng.randint(0, 2, size=num_samples // 50), 50)
    substring = np.concatenate([refstring[true_offset:], np.zeros(true_offset)])
    aligner = FFTAligner(max_offset_samples=6000)
    assert aligner.fit_transform(refstring, substring) == true_offset
