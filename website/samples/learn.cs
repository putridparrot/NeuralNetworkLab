// The examples come from y = 0.7x + 0.1, but the program is never told that.
double[] xs = [-1.0, -0.5, 0.0, 0.5, 1.0];
double[] ys = [-0.6, -0.25, 0.1, 0.45, 0.8];

double weight = 0, bias = 0;
double rate = 0.1; // the learning rate: how big a step to take

for (int epoch = 0; epoch <= 100; epoch++)
{
    double loss = 0, weightSlope = 0, biasSlope = 0;
    for (int i = 0; i < xs.Length; i++)
    {
        double guess = weight * xs[i] + bias; // forward
        double error = guess - ys[i];
        loss += error * error / xs.Length;    // the average squared error

        // How the loss would change if each number went up a little.
        weightSlope += 2 * error * xs[i] / xs.Length;
        biasSlope += 2 * error / xs.Length;
    }

    if (epoch % 20 == 0)
    {
        Console.WriteLine($"Epoch {epoch,3}: loss {loss:0.00000}, y = {weight:0.000}x + {bias:0.000}");
    }

    weight -= rate * weightSlope; // update: a small step downhill
    bias -= rate * biasSlope;
}
