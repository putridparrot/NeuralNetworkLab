using NeuralNetworkLab.Datasets;
using NeuralNetworkLab.Services;

namespace NeuralNetworkLab.UI.Tests;

public class DigitsTests
{
    [Fact]
    public void ADrawnFiveIsStillAFiveAfterALongRun()
    {
        // down the back, then round the bowl, leaning over: the page's settings without L2 call this a 3 by epoch 75
        var bowl = Enumerable.Range(0, 30).Select(i => (-120 + 260 * i / 29f) * MathF.PI / 180)
            .Select(a => (X: 0.25f + 0.33f * MathF.Cos(a), Y: 0.69f + 0.31f * MathF.Sin(a)));
        var five = new[] { (X: 0.55f, Y: 0f), (X: 0.08f, Y: 0f), (X: 0.04f, Y: 0.43f) }.Concat(bowl)
            .Select(p => (0.7f * p.X + 0.2f * p.Y, p.Y)).ToArray();

        using var digits = new DigitsState();
        for (var i = 0; i < 75; i++)
        {
            digits.Session.StepEpoch();
        }

        Assert.True(digits.Session.Current.TestAccuracy > 0.95);
        Assert.Equal(5, Dataset.Largest(digits.Session.Current.Network.Forward(DigitDrawing.ToImage([five]))));
    }
}
