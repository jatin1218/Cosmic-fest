from generator.iq_generator import generate_iq_signal
from generator.spectrum import compute_spectrum

def test_pipeline():
    iq = generate_iq_signal()
    spectrum = compute_spectrum(iq)

    assert len(iq) > 0
    assert len(spectrum) > 0

    print("Pipeline OK")