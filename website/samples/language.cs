string text = string.Join(' ',
    "this is the house that jack built.",
    "this is the malt that lay in the house that jack built.",
    "this is the rat that ate the malt that lay in the house that jack built.",
    "this is the cat that chased the rat that ate the malt that lay in the house that jack built.",
    "this is the dog that worried the cat that chased the rat that ate the malt that lay in the house that jack built.",
    "this is the cow that tossed the dog that worried the cat that chased the rat that ate the malt that lay in the house that jack built. ");

const int Context = 8; // how many characters it can look back at
char[] alphabet = text.Distinct().Order().ToArray();
var network = new Network(1, Context * alphabet.Length, 32, alphabet.Length);
var random = new Random(1);
int[] places = Enumerable.Range(Context, text.Length - Context).ToArray();

for (int epoch = 0; epoch <= 30; epoch++)
{
    if (epoch is 0 or 1 or 3 or 30)
    {
        Console.WriteLine($"Epoch {epoch}: {Write("this is ", 70, temperature: 0.7)}");
    }

    random.Shuffle(places);
    foreach (int i in places)
    {
        var answer = new double[alphabet.Length]; // all 0 except the character that really came next
        answer[Array.IndexOf(alphabet, text[i])] = 1;
        network.Learn(Encode(text[(i - Context)..i]), answer, rate: 0.1);
    }
}

Console.WriteLine();
foreach (string start in new[] { "this is ", " is the ", "se that " })
{
    var likeliest = alphabet.Zip(Chances(start, 1)).OrderByDescending(c => c.Second).Take(4);
    Console.WriteLine($"\"{start}\" then {string.Join(", ", likeliest.Select(c => $"{c.First} {c.Second:P0}"))}");
}

// Guesses a character, adds it to the end, and guesses again.
string Write(string start, int length, double temperature)
{
    string written = start;
    while (written.Length < length)
    {
        double[] chances = Chances(written[^Context..], temperature);
        double pick = random.NextDouble();
        int next = 0;
        while (next < chances.Length - 1 && (pick -= chances[next]) > 0)
        {
            next++;
        }

        written += alphabet[next];
    }

    return written;
}

// How likely each character is to come next. The chances add up to 1.
double[] Chances(string recent, double temperature)
{
    double[] scores = network.Predict(Encode(recent)).Select(p => Math.Pow(p, 1 / temperature)).ToArray();
    double total = scores.Sum();
    return scores.Select(s => s / total).ToArray();
}

// A network needs numbers. Each character becomes a row of 0s with a single 1, in its place in the alphabet.
double[] Encode(string recent)
{
    var inputs = new double[Context * alphabet.Length];
    for (int i = 0; i < Context; i++)
    {
        inputs[i * alphabet.Length + Array.IndexOf(alphabet, recent[i])] = 1;
    }

    return inputs;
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
