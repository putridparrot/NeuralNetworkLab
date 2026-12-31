namespace NeuralNetworkLab.Services;

/// <summary>What's being tried on the page that fools the digit reader. The network is the one in <see cref="DigitsState"/>.</summary>
public sealed class FoolState
{
    /// <summary>Which of the test digits to change, counting from 0. This one is a 7.</summary>
    public int Example { get; set; } = 7;

    /// <summary>Whether to change the user's drawing instead.</summary>
    public bool UseDrawing { get; set; }

    /// <summary>What it should be made to say, or null for whatever takes the least.</summary>
    public int? Target { get; set; }

    /// <summary>How much of the change to make: 1 is just enough.</summary>
    public float Amount { get; set; } = 1;

    /// <summary>Which random change to compare it with.</summary>
    public int Chance { get; set; }
}
