package autograd

import (
	"math"
	"testing"
)

const epsilon = 1e-6

func approxEqual(a, b float64) bool {
	return math.Abs(a-b) < epsilon
}

func TestAddForward(t *testing.T) {
	a := NewValue(2.0)
	b := NewValue(3.0)
	c := a.Add(b)
	if c.Data != 5.0 {
		t.Errorf("expected 5.0, got %f", c.Data)
	}
}

func TestMulForward(t *testing.T) {
	a := NewValue(3.0)
	b := NewValue(4.0)
	c := a.Mul(b)
	if c.Data != 12.0 {
		t.Errorf("expected 12.0, got %f", c.Data)
	}
}

func TestAddBackward(t *testing.T) {
	a := NewValue(2.0)
	b := NewValue(3.0)
	c := a.Add(b)
	c.Backward()

	if a.Grad != 1.0 {
		t.Errorf("expected grad 1.0 for a, got %f", a.Grad)
	}
	if b.Grad != 1.0 {
		t.Errorf("expected grad 1.0 for b, got %f", b.Grad)
	}
}

func TestMulBackward(t *testing.T) {
	a := NewValue(2.0)
	b := NewValue(3.0)
	c := a.Mul(b)
	c.Backward()

	if a.Grad != 3.0 {
		t.Errorf("expected grad 3.0 for a, got %f", a.Grad)
	}
	if b.Grad != 2.0 {
		t.Errorf("expected grad 2.0 for b, got %f", b.Grad)
	}
}

func TestChainedBackward(t *testing.T) {
	// f = (a * b) + (a * c)
	// df/da = b + c = 3 + 4 = 7
	a := NewValue(2.0)
	b := NewValue(3.0)
	c := NewValue(4.0)
	d := a.Mul(b)
	e := a.Mul(c)
	f := d.Add(e)
	f.Backward()

	if !approxEqual(a.Grad, 7.0) {
		t.Errorf("expected grad 7.0 for a, got %f", a.Grad)
	}
}

func TestReLUForward(t *testing.T) {
	a := NewValue(-3.0)
	b := a.ReLU()
	if b.Data != 0.0 {
		t.Errorf("expected 0.0, got %f", b.Data)
	}

	c := NewValue(5.0)
	d := c.ReLU()
	if d.Data != 5.0 {
		t.Errorf("expected 5.0, got %f", d.Data)
	}
}

func TestReLUBackward(t *testing.T) {
	a := NewValue(-3.0)
	b := a.ReLU()
	b.Backward()
	if a.Grad != 0.0 {
		t.Errorf("expected grad 0.0, got %f", a.Grad)
	}

	c := NewValue(5.0)
	d := c.ReLU()
	d.Backward()
	if c.Grad != 1.0 {
		t.Errorf("expected grad 1.0, got %f", c.Grad)
	}
}

func TestExpLog(t *testing.T) {
	a := NewValue(2.0)
	b := a.Exp()
	if !approxEqual(b.Data, math.Exp(2.0)) {
		t.Errorf("exp forward failed: expected %f, got %f", math.Exp(2.0), b.Data)
	}

	c := NewValue(3.0)
	d := c.Log()
	if !approxEqual(d.Data, math.Log(3.0)) {
		t.Errorf("log forward failed: expected %f, got %f", math.Log(3.0), d.Data)
	}
}

func TestExpLogBackward(t *testing.T) {
	// d/dx exp(x) = exp(x)
	a := NewValue(2.0)
	b := a.Exp()
	b.Backward()
	if !approxEqual(a.Grad, math.Exp(2.0)) {
		t.Errorf("exp backward failed: expected %f, got %f", math.Exp(2.0), a.Grad)
	}

	// d/dx log(x) = 1/x
	c := NewValue(3.0)
	d := c.Log()
	d.Backward()
	if !approxEqual(c.Grad, 1.0/3.0) {
		t.Errorf("log backward failed: expected %f, got %f", 1.0/3.0, c.Grad)
	}
}

func TestPowBackward(t *testing.T) {
	// d/dx x^3 = 3x^2 = 3*4 = 12
	a := NewValue(2.0)
	b := a.Pow(3)
	b.Backward()
	if !approxEqual(a.Grad, 12.0) {
		t.Errorf("expected grad 12.0, got %f", a.Grad)
	}
}

func TestSubDiv(t *testing.T) {
	a := NewValue(10.0)
	b := NewValue(3.0)

	c := a.Sub(b)
	if !approxEqual(c.Data, 7.0) {
		t.Errorf("sub failed: expected 7.0, got %f", c.Data)
	}

	d := a.Div(b)
	if !approxEqual(d.Data, 10.0/3.0) {
		t.Errorf("div failed: expected %f, got %f", 10.0/3.0, d.Data)
	}
}

// Test a more complex expression to verify gradient accumulation
func TestComplexExpression(t *testing.T) {
	// Softmax-like: exp(a) / (exp(a) + exp(b))
	a := NewValue(1.0)
	b := NewValue(2.0)

	ea := a.Exp()
	eb := b.Exp()
	denom := ea.Add(eb)
	result := ea.Div(denom)

	result.Backward()

	// Numerical gradient check
	h := 1e-5
	a1 := math.Exp(1.0) / (math.Exp(1.0) + math.Exp(2.0))
	a2 := math.Exp(1.0+h) / (math.Exp(1.0+h) + math.Exp(2.0))
	numericalGrad := (a2 - a1) / h

	if !approxEqual(a.Grad, numericalGrad) {
		t.Errorf("numerical gradient check failed: analytical=%f, numerical=%f", a.Grad, numericalGrad)
	}
}
