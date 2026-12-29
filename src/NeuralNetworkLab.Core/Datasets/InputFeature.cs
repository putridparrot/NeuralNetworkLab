namespace NeuralNetworkLab.Datasets;

/// <summary>What the input layer is given for a point (x1, x2). The extra ones are the point's coordinates, pre-bent.</summary>
public enum InputFeature
{
    X1,
    X2,
    X1Squared,
    X2Squared,
    X1TimesX2,
    SinX1,
    SinX2
}

public static class InputFeatures
{
    public static readonly IReadOnlyList<InputFeature> ForPlane = Enum.GetValues<InputFeature>();
    public static readonly IReadOnlyList<InputFeature> ForCurve = [InputFeature.X1, InputFeature.X1Squared, InputFeature.SinX1];

    public static string Name(InputFeature feature, bool curve = false) => feature switch
    {
        InputFeature.X1 => curve ? "x" : "x₁",
        InputFeature.X2 => "x₂",
        InputFeature.X1Squared => curve ? "x²" : "x₁²",
        InputFeature.X2Squared => "x₂²",
        InputFeature.X1TimesX2 => "x₁x₂",
        InputFeature.SinX1 => curve ? "sin πx" : "sin πx₁",
        _ => "sin πx₂"
    };

    public static float Value(InputFeature feature, float x1, float x2) => feature switch
    {
        InputFeature.X1 => x1,
        InputFeature.X2 => x2,
        InputFeature.X1Squared => x1 * x1,
        InputFeature.X2Squared => x2 * x2,
        InputFeature.X1TimesX2 => x1 * x2,
        InputFeature.SinX1 => MathF.Sin(MathF.PI * x1),
        _ => MathF.Sin(MathF.PI * x2)
    };

    public static float[] Values(IReadOnlyList<InputFeature> features, float x1, float x2)
    {
        var values = new float[features.Count];
        for (var i = 0; i < values.Length; i++)
        {
            values[i] = Value(features[i], x1, x2);
        }

        return values;
    }
}
