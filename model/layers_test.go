package model

import (
	"math"
	"testing"

	"github.com/azeebneuron/Go-GPT/autograd"
)

func approxEqual(a, b float64) bool {
	return math.Abs(a-b) < 1e-5
}

func TestLinear(t *testing.T) {
	// 2x2 identity matrix times [3, 4] should give [3, 4]
	w := [][]*autograd.Value{
		{autograd.NewValue(1), autograd.NewValue(0)},
		{autograd.NewValue(0), autograd.NewValue(1)},
	}
	x := []*autograd.Value{autograd.NewValue(3), autograd.NewValue(4)}

	out := Linear(x, w)
	if !approxEqual(out[0].Data, 3.0) || !approxEqual(out[1].Data, 4.0) {
		t.Errorf("identity linear failed: got [%f, %f]", out[0].Data, out[1].Data)
	}
}

func TestSoftmax(t *testing.T) {
	logits := []*autograd.Value{
		autograd.NewValue(1.0),
		autograd.NewValue(2.0),
		autograd.NewValue(3.0),
	}
	probs := Softmax(logits)

	// Should sum to 1
	sum := 0.0
	for _, p := range probs {
		sum += p.Data
	}
	if !approxEqual(sum, 1.0) {
		t.Errorf("softmax doesn't sum to 1: %f", sum)
	}

	// Should be monotonically increasing
	if probs[0].Data >= probs[1].Data || probs[1].Data >= probs[2].Data {
		t.Error("softmax not monotonically increasing for increasing inputs")
	}
}

func TestRMSNorm(t *testing.T) {
	x := []*autograd.Value{
		autograd.NewValue(1.0),
		autograd.NewValue(2.0),
		autograd.NewValue(3.0),
	}
	normed := RMSNorm(x)

	// After RMS norm, the RMS of the output should be approximately 1
	sumSq := 0.0
	for _, v := range normed {
		sumSq += v.Data * v.Data
	}
	rms := math.Sqrt(sumSq / float64(len(normed)))
	if !approxEqual(rms, 1.0) {
		t.Errorf("RMS after normalization should be ~1.0, got %f", rms)
	}
}

func TestSoftmaxBackward(t *testing.T) {
	logits := []*autograd.Value{
		autograd.NewValue(1.0),
		autograd.NewValue(2.0),
	}
	probs := Softmax(logits)

	// Take log of first probability (cross-entropy style)
	loss := probs[0].Log().ScalarMul(-1)
	loss.Backward()

	// Gradients should be finite and non-zero
	if math.IsNaN(logits[0].Grad) || math.IsInf(logits[0].Grad, 0) {
		t.Error("gradient is NaN or Inf")
	}
	if logits[0].Grad == 0 {
		t.Error("gradient should not be zero")
	}
}
