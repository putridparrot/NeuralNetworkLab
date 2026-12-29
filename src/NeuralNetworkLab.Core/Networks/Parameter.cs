namespace NeuralNetworkLab.Networks;

/// <summary>
/// A block of numbers the network learns (a layer's weights, or its biases), with the gradient of the loss for each one.
/// Both engines in the lab (the dense network and the tiny GPT) are trained by nudging parameters, so they share this type.
/// </summary>
public sealed class Parameter(string name, int rows, int columns)
{
    public string Name { get; } = name;
    public int Rows { get; } = rows;
    public int Columns { get; } = columns;

    /// <summary>The learned numbers, row by row.</summary>
    public float[] Values { get; } = new float[rows * columns];

    /// <summary>How the loss changes as each value goes up. Training moves the values the other way.</summary>
    public float[] Gradients { get; } = new float[rows * columns];

    public int Count => Values.Length;

    public float this[int row, int column]
    {
        get => Values[row * Columns + column];
        set => Values[row * Columns + column] = value;
    }

    public void ClearGradients() => Array.Clear(Gradients);

    public Parameter Clone()
    {
        var copy = new Parameter(Name, Rows, Columns);
        Values.CopyTo(copy.Values, 0);
        Gradients.CopyTo(copy.Gradients, 0);
        return copy;
    }
}
