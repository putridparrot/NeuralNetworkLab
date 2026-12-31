namespace NeuralNetworkLab.Activations;

public enum ActivationState
{
    Off,
    Partly,
    On
}

/// <summary>Whether a neuron counts as activated for one sum, in words. Only ReLU truly switches off, so each function has its own.</summary>
/// <param name="Label">A word or two, such as "Off".</param>
/// <param name="Why">What it's doing with the sum.</param>
public sealed record ActivationReading(ActivationState State, string Label, string Why)
{
    public static ActivationReading Of(ActivationKind kind, float z)
    {
        var says = Activation.Apply(kind, z);
        return kind switch
        {
            ActivationKind.Linear => new(ActivationState.Partly, "No on or off", "It passes the sum on, whatever it is."),
            ActivationKind.Sigmoid => says switch
            {
                >= 0.9f => new(ActivationState.On, "On", "Close to 1, which is as high as it goes."),
                <= 0.1f => new(ActivationState.Off, "Off", "Close to 0, which is as low as it goes."),
                _ => new(ActivationState.Partly, "Partly on", "Somewhere between off (0) and on (1).")
            },
            ActivationKind.Tanh => says switch
            {
                >= 0.1f => new(ActivationState.On, "On", "Above 0, and never more than 1."),
                <= -0.1f => new(ActivationState.On, "On, but negative", "Below 0 isn't off: it's saying the opposite, down to -1."),
                _ => new(ActivationState.Off, "Off", "Close to 0, so it says very little.")
            },
            ActivationKind.ReLU => z > 0
                ? new(ActivationState.On, "On", "Above 0, so it passes the sum on.")
                : new(ActivationState.Off, "Off", "Not above 0, so it says exactly 0."),
            ActivationKind.LeakyReLU => z > 0
                ? new(ActivationState.On, "On", "Above 0, so it passes the sum on.")
                : new(ActivationState.Off, "Almost off", "It lets a hundredth of the sum through, so it can still learn."),
            ActivationKind.Elu => z > 0
                ? new(ActivationState.On, "On", "Above 0, so it passes the sum on.")
                : new(ActivationState.Partly, "Held back", "It curves away and never goes below -1."),
            ActivationKind.Gelu => z switch
            {
                >= 1 => new(ActivationState.On, "On", "It passes most or all of the sum on."),
                <= -2 => new(ActivationState.Off, "Off", "Next to nothing gets through."),
                _ => new(ActivationState.Partly, "Partly on", "It's on the bend, where only some of the sum gets through.")
            },
            _ => throw new ArgumentException($"{kind} works on a whole layer, not one value.", nameof(kind))
        };
    }
}
