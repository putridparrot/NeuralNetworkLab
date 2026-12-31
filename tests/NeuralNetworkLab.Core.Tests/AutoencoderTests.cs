using NeuralNetworkLab.Datasets;
using NeuralNetworkLab.Training;

namespace NeuralNetworkLab.Core.Tests;

public class AutoencoderTests
{
    [Fact]
    public void ThePictureIsItsOwnAnswer()
    {
        Assert.All(Autoencoder.Data.Train.Take(20), s => Assert.Same(s.Inputs, s.Target));
        Assert.Equal(DigitsDataset.Load().Test.Select(s => s.Inputs), Autoencoder.Data.Test.Select(s => s.Inputs)); // the same order, so they can be told apart on the map
    }

    [Fact]
    public void TheTwoHalvesMakeTheWhole()
    {
        var network = new TrainingSession(Autoencoder.Spec(), Autoencoder.Data).Current.Network.Clone();
        var picture = Autoencoder.Data.Test[0].Inputs;
        var whole = network.Forward(picture).ToArray();
        var numbers = Autoencoder.Squeeze(network, picture);
        network.Forward(Autoencoder.Data.Test[1].Inputs); // nothing of the first may be left behind
        Assert.Equal(2, numbers.Length);
        Assert.Equal(whole, Autoencoder.Redraw(network, numbers));
    }

    /// <summary>What the page, the lesson and the guide say.</summary>
    [Fact]
    public void ItRedrawsAndGroupsDigitsItWasNeverToldApart()
    {
        var ends = new[] { 2, 8 }.AsParallel().AsOrdered().Select(n => TrainingTests.Train(Autoencoder.Spec(n), 20, Autoencoder.Data)).ToArray();
        Assert.InRange(Autoencoder.AverageLoss, 0.07, 0.08);
        Assert.InRange(ends[0].TestLoss!.Value, 0.034, 0.042); // "about 0.038"
        Assert.True(ends[1].TestLoss < ends[0].TestLoss / 2, $"{ends[1].TestLoss}");

        var network = ends[0].Network.Clone();
        var places = DigitsDataset.Load().Test.Select(s => (Code: Autoencoder.Squeeze(network, s.Inputs), s.Class)).ToArray();
        static float Apart(float[] a, float[] b) => (a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]);
        var alike = places.Take(300).Count(p => places.Where(q => q != p).MinBy(q => Apart(p.Code, q.Code)).Class == p.Class);
        Assert.True(alike > 180, $"{alike} of 300 have the same digit nearest: by luck it would be 30");
    }
}
