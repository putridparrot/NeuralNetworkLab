// Points scattered over a square. The answer is 1 inside a circle and 0 outside it.
var random = new Random(1);
var points = new (double[] Input, double[] Answer)[600];
for (int i = 0; i < points.Length; i++)
{
    double x = random.NextDouble() * 2 - 1, y = random.NextDouble() * 2 - 1;
    points[i] = ([x, y], [x * x + y * y < 0.5 ? 1 : 0]);
}

// Learn from 400 of them and keep 200 back, to test it on points it has never seen.
var training = points[..400];
var test = points[400..];
var network = new Network(1, 2, 8, 1);

for (int epoch = 0; epoch <= 200; epoch++)
{
    if (epoch % 50 == 0)
    {
        Console.WriteLine($"Epoch {epoch,3}: {Right(training):P0} right in training, {Right(test):P0} in the test");
    }

    random.Shuffle(training); // a new order each time
    foreach (var (input, answer) in training)
    {
        network.Learn(input, answer, rate: 0.05);
    }
}

// Ask it about the whole square and draw what it says.
for (double y = 0.9; y > -1; y -= 0.2)
{
    for (double x = -0.95; x < 1; x += 0.1)
    {
        Console.Write(network.Predict([x, y])[0] > 0.5 ? '#' : '.');
    }

    Console.WriteLine();
}

double Right((double[] Input, double[] Answer)[] examples) =>
    examples.Average(e => network.Predict(e.Input)[0] > 0.5 == (e.Answer[0] == 1) ? 1.0 : 0.0);

// Layers of neurons, each feeding the next. new Network(1, 2, 8, 1) has 2 inputs, 8 hidden neurons and 1 output.
class Network
{
    private readonly Layer[] _layers;

    public Network(int seed, params int[] sizes)
    {
        var random = new Random(seed);
        _layers = new Layer[sizes.Length - 1];
        for (int i = 0; i < _layers.Length; i++)
        {
            _layers[i] = new Layer(sizes[i], sizes[i + 1], isOutput: i == _layers.Length - 1, random);
        }
    }

    public double[] Predict(double[] values)
    {
        foreach (Layer layer in _layers)
        {
            values = layer.Forward(values);
        }

        return values;
    }

    // One round of learning on one example. Gives back the blame for the inputs.
    public double[] Learn(double[] inputs, double[] answers, double rate)
    {
        double[] outputs = Predict(inputs);
        double[] blame = outputs.Zip(answers, (output, answer) => output - answer).ToArray();
        for (int i = _layers.Length - 1; i >= 0; i--)
        {
            blame = _layers[i].Backward(blame, rate);
        }

        return blame;
    }
}

class Layer
{
    private readonly double[,] _weights; // [neuron, input]
    private readonly double[] _biases;
    private readonly bool _isOutput;
    private double[] _inputs = [];
    private double[] _outputs = [];

    public Layer(int inputs, int neurons, bool isOutput, Random random)
    {
        _weights = new double[neurons, inputs];
        _biases = new double[neurons];
        _isOutput = isOutput;

        // The more inputs there are to add up, the smaller each weight should start.
        double range = Math.Sqrt(6.0 / (inputs + neurons));
        for (int n = 0; n < neurons; n++)
        {
            for (int i = 0; i < inputs; i++)
            {
                _weights[n, i] = (random.NextDouble() * 2 - 1) * range;
            }
        }
    }

    public double[] Forward(double[] inputs)
    {
        _inputs = inputs;
        _outputs = new double[_biases.Length];
        for (int n = 0; n < _outputs.Length; n++)
        {
            double sum = _biases[n];
            for (int i = 0; i < inputs.Length; i++)
            {
                sum += _weights[n, i] * inputs[i];
            }

            _outputs[n] = _isOutput ? 1 / (1 + Math.Exp(-sum)) : Math.Tanh(sum);
        }

        return _outputs;
    }

    // Takes the blame for each output, corrects the weights, and gives back the blame for each input.
    public double[] Backward(double[] blame, double rate)
    {
        var inputBlame = new double[_inputs.Length];
        for (int n = 0; n < _outputs.Length; n++)
        {
            double slope = _isOutput ? 1 : 1 - _outputs[n] * _outputs[n];
            double delta = blame[n] * slope;
            for (int i = 0; i < _inputs.Length; i++)
            {
                inputBlame[i] += delta * _weights[n, i]; // before the weight changes
                _weights[n, i] -= rate * delta * _inputs[i];
            }

            _biases[n] -= rate * delta;
        }

        return inputBlame;
    }
}
