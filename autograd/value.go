package autograd

import "math"

// Value represents a node in the computation graph.
// It holds a scalar value and tracks the graph structure for backpropagation.
type Value struct {
	Data       float64
	Grad       float64
	children   []*Value
	localGrads []float64
}

// NewValue creates a leaf Value node with no children.
func NewValue(data float64) *Value {
	return &Value{Data: data}
}

// Add returns a new Value representing self + other.
func (v *Value) Add(other *Value) *Value {
	return &Value{
		Data:       v.Data + other.Data,
		children:   []*Value{v, other},
		localGrads: []float64{1, 1},
	}
}

// Mul returns a new Value representing self * other.
func (v *Value) Mul(other *Value) *Value {
	return &Value{
		Data:       v.Data * other.Data,
		children:   []*Value{v, other},
		localGrads: []float64{other.Data, v.Data},
	}
}

// Pow returns a new Value representing self ** exp.
func (v *Value) Pow(exp float64) *Value {
	return &Value{
		Data:       math.Pow(v.Data, exp),
		children:   []*Value{v},
		localGrads: []float64{exp * math.Pow(v.Data, exp-1)},
	}
}

// Log returns a new Value representing ln(self).
func (v *Value) Log() *Value {
	return &Value{
		Data:       math.Log(v.Data),
		children:   []*Value{v},
		localGrads: []float64{1.0 / v.Data},
	}
}

// Exp returns a new Value representing e^self.
func (v *Value) Exp() *Value {
	out := math.Exp(v.Data)
	return &Value{
		Data:       out,
		children:   []*Value{v},
		localGrads: []float64{out},
	}
}

// ReLU returns a new Value representing max(0, self).
func (v *Value) ReLU() *Value {
	out := 0.0
	grad := 0.0
	if v.Data > 0 {
		out = v.Data
		grad = 1.0
	}
	return &Value{
		Data:       out,
		children:   []*Value{v},
		localGrads: []float64{grad},
	}
}

// Neg returns -self.
func (v *Value) Neg() *Value {
	return v.Mul(NewValue(-1))
}

// Sub returns self - other.
func (v *Value) Sub(other *Value) *Value {
	return v.Add(other.Neg())
}

// Div returns self / other.
func (v *Value) Div(other *Value) *Value {
	return v.Mul(other.Pow(-1))
}

// ScalarMul multiplies by a plain float64.
func (v *Value) ScalarMul(s float64) *Value {
	return v.Mul(NewValue(s))
}

// ScalarAdd adds a plain float64.
func (v *Value) ScalarAdd(s float64) *Value {
	return v.Add(NewValue(s))
}

// Backward computes gradients for all nodes in the computation graph
// via reverse-mode automatic differentiation (backpropagation).
func (v *Value) Backward() {
	// Build topological ordering
	topo := make([]*Value, 0)
	visited := make(map[*Value]bool)

	var buildTopo func(node *Value)
	buildTopo = func(node *Value) {
		if visited[node] {
			return
		}
		visited[node] = true
		for _, child := range node.children {
			buildTopo(child)
		}
		topo = append(topo, node)
	}
	buildTopo(v)

	// Backprop: walk the graph in reverse topological order
	v.Grad = 1.0
	for i := len(topo) - 1; i >= 0; i-- {
		node := topo[i]
		for j, child := range node.children {
			child.Grad += node.localGrads[j] * node.Grad
		}
	}
}

// ZeroGrad resets the gradient to zero.
func (v *Value) ZeroGrad() {
	v.Grad = 0
}
