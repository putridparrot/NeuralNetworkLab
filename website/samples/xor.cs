double[][] inputs = [[0, 0], [0, 1], [1, 0], [1, 1]];
double[] answers = [0, 1, 1, 0];

const int Hidden = 4;
const double Rate = 0.5;
var random = new Random(1);

// Hidden layer: a weight for each input to each neuron, and a bias for each neuron.
var hiddenWeights = new double[Hidden, 2];
var hiddenBiases = new double[Hidden];
// Output neuron: a weight for each hidden neuron, and a bias.
var outputWeights = new double[Hidden];
double outputBias = 0;

// Start with random weights. If they were all equal, the neurons would stay copies of each other.
for (int h = 0; h < Hidden; h++)
{
    hiddenWeights[h, 0] = random.NextDouble() * 2 - 1;
    hiddenWeights[h, 1] = random.NextDouble() * 2 - 1;
    outputWeights[h] = random.NextDouble() * 2 - 1;
}

var hidden = new double[Hidden]; // what the hidden neurons last said

for (int epoch = 0; epoch <= 2000; epoch++)
{
    double loss = 0;
    for (int i = 0; i < inputs.Length; i++)
    {
        double[] x = inputs[i];

        // 1. Forward
        double output = Forward(x);

        // 2. Loss (cross-entropy: being sure and wrong costs the most)
        loss -= Math.Log(answers[i] == 1 ? output : 1 - output) / inputs.Length;

        // 3. Backward: the output's blame, then each hidden neuron's share of it
        double outputBlame = output - answers[i];
        for (int h = 0; h < Hidden; h++)
        {
            double slope = 1 - hidden[h] * hidden[h]; // the slope of tanh
            double hiddenBlame = outputBlame * outputWeights[h] * slope;

            // 4. Update: blame times input, a small step the other way
            outputWeights[h] -= Rate * outputBlame * hidden[h];
            hiddenWeights[h, 0] -= Rate * hiddenBlame * x[0];
            hiddenWeights[h, 1] -= Rate * hiddenBlame * x[1];
            hiddenBiases[h] -= Rate * hiddenBlame;
        }

        outputBias -= Rate * outputBlame;
    }

    if (epoch % 500 == 0)
    {
        Console.WriteLine($"Epoch {epoch,4}: loss {loss:0.0000}");
    }
}

foreach (double[] x in inputs)
{
    Console.WriteLine($"{x[0]}, {x[1]} -> {Forward(x):0.00}");
}

double Forward(double[] x)
{
    double sum = outputBias;
    for (int h = 0; h < Hidden; h++)
    {
        hidden[h] = Math.Tanh(hiddenWeights[h, 0] * x[0] + hiddenWeights[h, 1] * x[1] + hiddenBiases[h]);
        sum += outputWeights[h] * hidden[h];
    }

    return 1 / (1 + Math.Exp(-sum)); // sigmoid
}
