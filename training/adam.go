package training

import (
	"math"

	"github.com/azeebneuron/Go-GPT/autograd"
)

// AdamConfig holds the hyperparameters for the Adam optimizer.
type AdamConfig struct {
	LearningRate float64
	Beta1        float64
	Beta2        float64
	Eps          float64
}

// DefaultAdamConfig returns sensible defaults for small-scale training.
func DefaultAdamConfig() AdamConfig {
	return AdamConfig{
		LearningRate: 0.01,
		Beta1:        0.85,
		Beta2:        0.99,
		Eps:          1e-8,
	}
}

// Adam implements the Adam optimizer with linear learning rate decay.
type Adam struct {
	cfg    AdamConfig
	params []*autograd.Value
	m      []float64 // first moment estimates
	v      []float64 // second moment estimates
}

// NewAdam creates an Adam optimizer for the given parameters.
func NewAdam(params []*autograd.Value, cfg AdamConfig) *Adam {
	return &Adam{
		cfg:    cfg,
		params: params,
		m:      make([]float64, len(params)),
		v:      make([]float64, len(params)),
	}
}

// Step performs one optimization step with linear LR decay.
// step is the current step (0-indexed), numSteps is the total training steps.
func (a *Adam) Step(step, numSteps int) {
	// Linear learning rate decay
	lrT := a.cfg.LearningRate * (1.0 - float64(step)/float64(numSteps))

	for i, p := range a.params {
		// Update biased first and second moment estimates
		a.m[i] = a.cfg.Beta1*a.m[i] + (1-a.cfg.Beta1)*p.Grad
		a.v[i] = a.cfg.Beta2*a.v[i] + (1-a.cfg.Beta2)*p.Grad*p.Grad

		// Bias correction
		mHat := a.m[i] / (1 - math.Pow(a.cfg.Beta1, float64(step+1)))
		vHat := a.v[i] / (1 - math.Pow(a.cfg.Beta2, float64(step+1)))

		// Update parameter
		p.Data -= lrT * mHat / (math.Sqrt(vHat) + a.cfg.Eps)

		// Zero gradient for next iteration
		p.ZeroGrad()
	}
}
