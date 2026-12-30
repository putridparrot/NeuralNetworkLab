// Run it with the folder that holds the two data files:
//   dotnet run filters.cs path/to/folder
string folder = args.Length > 0 ? args[0] : ".";
var training = Load(Path.Combine(folder, "optdigits.tra"));
var test = Load(Path.Combine(folder, "optdigits.tes"));
var moved = test.Select(t => (Move(t.Pixels), t.Digit)).ToArray();

var filters = new Filters(1, 8);
var network = new Network(1, filters.Outputs, 32, 10); // it's given what the filters found, not the pixels
var plain = new Network(1, 64, 32, 10); // the last chapter's, to compare

var random = new Random(1);
for (int epoch = 1; epoch <= 10; epoch++)
{
    random.Shuffle(training);
    foreach (var (pixels, digit) in training)
    {
        var answer = new double[10]; // all 0 except the right digit
        answer[digit] = 1;
        double[] blame = network.Learn(filters.Forward(pixels), answer, rate: 0.02);
        filters.Backward(blame, rate: 0.02);
        plain.Learn(pixels, answer, rate: 0.02);
    }
}

Console.WriteLine($"Plain network:  {Right(test, plain.Predict):P1} right, {Right(moved, plain.Predict):P1} once moved");
Console.WriteLine($"With filters:   {Right(test, Look):P1} right, {Right(moved, Look):P1} once moved");

double[] Look(double[] pixels) => network.Predict(filters.Forward(pixels));

// The share it gets right. Its answer is the digit whose output is highest.
static double Right((double[] Pixels, int Digit)[] digits, Func<double[], double[]> predict) =>
    digits.Average(d => predict(d.Pixels) is var outputs && Array.IndexOf(outputs, outputs.Max()) == d.Digit ? 1.0 : 0.0);

// The same picture, one pixel to the right.
static double[] Move(double[] pixels) => pixels.Select((_, i) => i % 8 == 0 ? 0 : pixels[i - 1]).ToArray();

// Each line is 64 numbers from 0 to 16, how dark each pixel is, and then the digit.
static (double[] Pixels, int Digit)[] Load(string file) =>
    File.ReadLines(file).Select(line => line.Split(',').Select(int.Parse).ToArray())
        .Select(n => (n[..64].Select(v => v / 16.0).ToArray(), n[64])).ToArray();

// Small patterns of 3x3 weights that slide over an 8x8 picture. Each makes a 6x6 map of where it found its pattern.
class Filters
{
    private const int Side = 8, Size = 3, MapSide = Side - Size + 1, Pool = 2, PooledSide = MapSide / Pool;

    private readonly double[,,] _weights; // [filter, down, across]
    private readonly double[] _biases;
    private double[] _picture = [];
    private double[] _outputs = [];
    private (int Y, int X)[] _strongest = [];

    public Filters(int seed, int count)
    {
        var random = new Random(seed);
        _weights = new double[count, Size, Size];
        _biases = new double[count];
        for (int i = 0; i < _weights.Length; i++)
        {
            _weights[i / (Size * Size), i / Size % Size, i % Size] = random.NextDouble() - 0.5;
        }
    }

    public int Outputs => _biases.Length * PooledSide * PooledSide;

    public double[] Forward(double[] picture)
    {
        _picture = picture;
        _outputs = new double[Outputs];
        _strongest = new (int, int)[Outputs];
        for (int o = 0; o < Outputs; o++)
        {
            // Pooling: of each 2x2 places in the map, only the strongest goes on.
            var (filter, top, left) = Place(o);
            for (int y = top; y < top + Pool; y++)
            {
                for (int x = left; x < left + Pool; x++)
                {
                    double found = Match(filter, y, x);
                    if (found > _outputs[o])
                    {
                        _outputs[o] = found;
                        _strongest[o] = (y, x);
                    }
                }
            }
        }

        return _outputs;
    }

    // Takes the blame for each output, and corrects the weights that made it.
    public void Backward(double[] blame, double rate)
    {
        for (int o = 0; o < Outputs; o++)
        {
            if (_outputs[o] == 0)
            {
                continue; // it found nothing, so none of this is its fault
            }

            var (filter, _, _) = Place(o);
            var (y, x) = _strongest[o];
            for (int down = 0; down < Size; down++)
            {
                for (int across = 0; across < Size; across++)
                {
                    _weights[filter, down, across] -= rate * blame[o] * _picture[(y + down) * Side + x + across];
                }
            }

            _biases[filter] -= rate * blame[o];
        }
    }

    // One neuron's sum, but it only sees the 3x3 pixels under the filter.
    private double Match(int filter, int y, int x)
    {
        double sum = _biases[filter];
        for (int down = 0; down < Size; down++)
        {
            for (int across = 0; across < Size; across++)
            {
                sum += _weights[filter, down, across] * _picture[(y + down) * Side + x + across];
            }
        }

        return sum;
    }

    // Which filter an output belongs to, and the top left of its 2x2 places in the map.
    private static (int Filter, int Top, int Left) Place(int output) =>
        (output / (PooledSide * PooledSide), output / PooledSide % PooledSide * Pool, output % PooledSide * Pool);
}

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
