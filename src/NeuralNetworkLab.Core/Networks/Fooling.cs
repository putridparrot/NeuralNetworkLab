using NeuralNetworkLab.Datasets;

namespace NeuralNetworkLab.Networks;

/// <summary>A small change to a picture that makes a network give another answer.</summary>
/// <param name="From">What it said before.</param>
/// <param name="To">What it says with the change.</param>
/// <param name="Change">What to add to each pixel.</param>
public sealed record PictureChange(int From, int To, float[] Change)
{
    /// <summary>How big the change is: the root of the sum of the squares, so that two changes can be compared.</summary>
    public float Size { get; } = Fooling.Length(Change);
}

/// <summary>How a network did when a number of pictures were changed.</summary>
/// <param name="Pictures">How many pictures it got right to begin with, and so were tried.</param>
/// <param name="Fooled">How many of those a worked-out change fooled it on.</param>
/// <param name="FooledByChance">How many a random change of the same size did.</param>
/// <param name="PixelChange">How much those changes altered a pixel, on average, from 0 to 1.</param>
public sealed record FoolingSurvey(int Pictures, int Fooled, int FooledByChance, float PixelChange);

/// <summary>
/// Finds small changes that fool a network that recognises pictures. It's learning turned round: backpropagation says how
/// the answer changes with each pixel instead of each weight, and it's the picture that's changed. The weights aren't touched.
/// </summary>
public static class Fooling
{
    private const int Goes = 60;

    /// <summary>Looks for the smallest change that makes the network say <paramref name="target"/>.</summary>
    /// <returns>Null if it says that already, or no change was found.</returns>
    public static PictureChange? Find(DenseNetwork network, float[] picture, int target)
    {
        var from = Dataset.Largest(network.Forward(picture));
        if (from == target)
        {
            return null;
        }

        var changed = picture.ToArray();
        var blame = new float[network.Output.NeuronCount];
        for (var go = 0; go < Goes; go++)
        {
            network.Forward(changed);
            var scores = network.Output.Sums;
            var rival = Rival(scores, target);
            var behind = scores[rival] - scores[target];
            if (!float.IsFinite(behind))
            {
                return null;
            }

            if (behind < 0)
            {
                return new PictureChange(from, target, Smallest(network, picture, changed, target));
            }

            // how the gap between the two scores changes with each pixel
            Array.Clear(blame);
            (blame[target], blame[rival]) = (1, -1);
            var slopes = network.InputGradients(blame);
            for (var i = 0; i < slopes.Length; i++)
            {
                if ((slopes[i] < 0 && changed[i] <= 0) || (slopes[i] > 0 && changed[i] >= 1))
                {
                    slopes[i] = 0; // it's as light or as dark as it can be already
                }
            }

            var steepness = slopes.Sum(s => s * s);
            if (steepness < 1e-12f)
            {
                return null; // nothing to go by
            }

            // if the scores were straight lines, this would close the gap in one go
            var step = (behind * 1.02f + 1e-3f) / steepness;
            for (var i = 0; i < changed.Length; i++)
            {
                changed[i] = Math.Clamp(changed[i] + step * slopes[i], 0, 1);
            }
        }

        return null;
    }

    /// <summary>The smallest of the changes that lead to each other answer.</summary>
    public static PictureChange? Easiest(DenseNetwork network, float[] picture) =>
        Enumerable.Range(0, network.Output.NeuronCount).Select(target => Find(network, picture, target)).OfType<PictureChange>().MinBy(c => c.Size);

    /// <summary>The picture with some of a change made to it.</summary>
    /// <param name="amount">1 for all of it, or more to overdo it.</param>
    public static float[] Apply(float[] picture, float[] change, float amount = 1)
    {
        var changed = new float[picture.Length];
        for (var i = 0; i < changed.Length; i++)
        {
            changed[i] = Math.Clamp(picture[i] + amount * change[i], 0, 1);
        }

        return changed;
    }

    /// <summary>The picture with a random change of a given size, to compare.</summary>
    public static float[] ApplyRandom(float[] picture, float size, Random random)
    {
        var noise = picture.Select(_ => 2 * random.NextSingle() - 1).ToArray();
        // some of it is lost on pixels that can't get lighter or darker, so it takes more to end up the same size
        float low = 0, high = 1;
        while (Distance(picture, Apply(picture, noise, high)) < size && high < 1000)
        {
            (low, high) = (high, 2 * high);
        }

        for (var i = 0; i < 12; i++)
        {
            var middle = (low + high) / 2;
            (low, high) = Distance(picture, Apply(picture, noise, middle)) < size ? (middle, high) : (low, middle);
        }

        return Apply(picture, noise, high);
    }

    /// <summary>Tries to fool a network on pictures it gets right, then tries random changes of the same sizes.</summary>
    public static FoolingSurvey Survey(DenseNetwork network, IEnumerable<Sample> samples)
    {
        var random = new Random(1);
        var copy = network.Clone();
        var (pictures, fooled, chance, altered) = (0, 0, 0, 0f);
        foreach (var sample in samples)
        {
            if (Dataset.Largest(copy.Forward(sample.Inputs)) != sample.Class)
            {
                continue;
            }

            pictures++;
            if (Easiest(copy, sample.Inputs) is { } found)
            {
                fooled++;
                altered += found.Change.Average(MathF.Abs);
                chance += Dataset.Largest(copy.Forward(ApplyRandom(sample.Inputs, found.Size, random))) != sample.Class ? 1 : 0;
            }
        }

        return new FoolingSurvey(pictures, fooled, chance, fooled == 0 ? 0 : altered / fooled);
    }

    internal static float Length(float[] change) => MathF.Sqrt(change.Sum(c => c * c));

    private static float Distance(float[] a, float[] b) => MathF.Sqrt(a.Zip(b, (x, y) => (x - y) * (x - y)).Sum());

    /// <summary>The highest score apart from the target's.</summary>
    private static int Rival(float[] scores, int target)
    {
        var best = target == 0 ? 1 : 0;
        for (var i = 0; i < scores.Length; i++)
        {
            best = i != target && scores[i] > scores[best] ? i : best;
        }

        return best;
    }

    /// <summary>The last step usually goes a little too far, so this goes back to just past where the answer changes.</summary>
    private static float[] Smallest(DenseNetwork network, float[] picture, float[] changed, int target)
    {
        var change = changed.Zip(picture, (c, p) => c - p).ToArray();
        float low = 0, high = 1;
        for (var i = 0; i < 12; i++)
        {
            var middle = (low + high) / 2;
            (low, high) = Dataset.Largest(network.Forward(Apply(picture, change, middle))) == target ? (low, middle) : (middle, high);
        }

        return change.Select(c => c * high).ToArray();
    }
}
