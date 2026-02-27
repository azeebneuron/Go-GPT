package model

import (
	"math"

	"github.com/azeebneuron/Go-GPT/autograd"
)

// Linear computes a matrix-vector product: y = W @ x
// w has shape [nout][nin], x has shape [nin]
func Linear(x []*autograd.Value, w [][]*autograd.Value) []*autograd.Value {
	out := make([]*autograd.Value, len(w))
	for i, row := range w {
		sum := autograd.NewValue(0)
		for j, wij := range row {
			sum = sum.Add(wij.Mul(x[j]))
		}
		out[i] = sum
	}
	return out
}

// Softmax computes the softmax of a slice of Values.
// Uses the max-subtraction trick for numerical stability.
func Softmax(logits []*autograd.Value) []*autograd.Value {
	// Find max for numerical stability
	maxVal := logits[0].Data
	for _, v := range logits[1:] {
		if v.Data > maxVal {
			maxVal = v.Data
		}
	}

	// exp(x - max)
	exps := make([]*autograd.Value, len(logits))
	for i, v := range logits {
		exps[i] = v.ScalarAdd(-maxVal).Exp()
	}

	// sum of exps
	total := autograd.NewValue(0)
	for _, e := range exps {
		total = total.Add(e)
	}

	// normalize
	probs := make([]*autograd.Value, len(logits))
	for i, e := range exps {
		probs[i] = e.Div(total)
	}
	return probs
}

// RMSNorm applies Root Mean Square normalization to a vector.
// norm(x) = x / sqrt(mean(x^2) + eps)
func RMSNorm(x []*autograd.Value) []*autograd.Value {
	n := float64(len(x))

	// mean of squares
	ms := autograd.NewValue(0)
	for _, xi := range x {
		ms = ms.Add(xi.Mul(xi))
	}
	ms = ms.ScalarMul(1.0 / n)

	// 1 / sqrt(ms + eps)
	scale := ms.ScalarAdd(1e-5).Pow(-0.5)

	// scale each element
	out := make([]*autograd.Value, len(x))
	for i, xi := range x {
		out[i] = xi.Mul(scale)
	}
	return out
}

// VecAdd adds two vectors element-wise.
func VecAdd(a, b []*autograd.Value) []*autograd.Value {
	out := make([]*autograd.Value, len(a))
	for i := range a {
		out[i] = a[i].Add(b[i])
	}
	return out
}

// ReLUVec applies ReLU to each element of a vector.
func ReLUVec(x []*autograd.Value) []*autograd.Value {
	out := make([]*autograd.Value, len(x))
	for i, xi := range x {
		out[i] = xi.ReLU()
	}
	return out
}

// ScaleVec divides each element of a vector by a scalar.
// Used for attention scaling: q*k / sqrt(d_k)
func ScaleVec(x []*autograd.Value, scale float64) []*autograd.Value {
	s := 1.0 / math.Sqrt(scale)
	out := make([]*autograd.Value, len(x))
	for i, xi := range x {
		out[i] = xi.ScalarMul(s)
	}
	return out
}
