// A neuron that decides whether to take an umbrella.
double[] inputs = [0.8, 0.3];   // how cloudy it is and how windy, from 0 to 1
double[] weights = [4.0, -1.0]; // how much each one matters
double bias = -2.0;             // how reluctant it is to say yes

double sum = bias;
for (int i = 0; i < inputs.Length; i++)
{
    sum += weights[i] * inputs[i];
}

double output = Sigmoid(sum);

Console.WriteLine($"Sum:    {sum:0.00}");
Console.WriteLine($"Output: {output:0.00}");
Console.WriteLine(output > 0.5 ? "Take the umbrella" : "Leave it at home");

// Squashes any number into the range 0 to 1.
static double Sigmoid(double z) => 1 / (1 + Math.Exp(-z));
