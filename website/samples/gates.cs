double[][] inputs = [[0, 0], [0, 1], [1, 0], [1, 1]];

Train("AND", [0, 0, 0, 1]);
Train("XOR", [0, 1, 1, 0]);

void Train(string name, double[] answers)
{
    double w1 = 0, w2 = 0, bias = 0, rate = 0.5;

    for (int epoch = 0; epoch < 2000; epoch++)
    {
        for (int i = 0; i < inputs.Length; i++)
        {
            double error = Predict(inputs[i]) - answers[i];
            w1 -= rate * error * inputs[i][0];
            w2 -= rate * error * inputs[i][1];
            bias -= rate * error;
        }
    }

    Console.WriteLine(name);
    for (int i = 0; i < inputs.Length; i++)
    {
        Console.WriteLine($"  {inputs[i][0]}, {inputs[i][1]} -> {Predict(inputs[i]):0.00}  (should be {answers[i]})");
    }

    double Predict(double[] x) => Sigmoid(w1 * x[0] + w2 * x[1] + bias);
}

static double Sigmoid(double z) => 1 / (1 + Math.Exp(-z));
