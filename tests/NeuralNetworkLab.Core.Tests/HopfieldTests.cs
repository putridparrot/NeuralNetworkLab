using NeuralNetworkLab.Memories;

namespace NeuralNetworkLab.Core.Tests;

public class HopfieldTests
{
    private static HopfieldNetwork Remembering(params string[] names) => new(Shape.Count, names.Select(n => Shape.Get(n).Squares));

    private static int Holding(params string[] names)
    {
        var network = Remembering(names);
        return names.Count(n => network.IsSettled(Shape.Get(n).Squares));
    }

    private static bool[] Damaged(IReadOnlyList<bool> squares, int count, Random random)
    {
        var damaged = squares.ToArray();
        var order = Enumerable.Range(0, damaged.Length).ToArray();
        random.Shuffle(order);
        foreach (var i in order.Take(count))
        {
            damaged[i] = !damaged[i];
        }

        return damaged;
    }

    [Fact]
    public void LinksGoBothWaysAndNeverToItself()
    {
        var network = Remembering("X", "T", "L", "Heart");
        for (var a = 0; a < Shape.Count; a++)
        {
            Assert.Equal(0, network.Links(a)[a]);
            for (var b = 0; b < a; b++)
            {
                Assert.Equal(network.Links(a)[b], network.Links(b)[a]);
            }
        }
    }

    [Fact]
    public void NoTurnRaisesTheEnergy()
    {
        var network = Remembering("X", "T", "L", "Heart", "H", "Z");
        var random = new Random(1);
        for (var run = 0; run < 20; run++)
        {
            var state = Enumerable.Range(0, Shape.Count).Select(_ => random.Next(2) == 0).ToArray();
            var energy = network.Energy(state);
            for (var turn = 0; turn < 300; turn++)
            {
                var changed = network.Update(state, random.Next(Shape.Count));
                var next = network.Energy(state);
                Assert.True(changed ? next < energy : Math.Abs(next - energy) < 1e-9);
                energy = next;
            }

            network.Settle(state, random);
            Assert.True(network.IsSettled(state));
        }
    }

    [Fact]
    public void RepairsWhatItRemembers()
    {
        string[] names = ["X", "T", "L"];
        var network = Remembering(names);
        var random = new Random(1);
        var right = 0;
        foreach (var name in names)
        {
            for (var i = 0; i < 100; i++)
            {
                var state = Damaged(Shape.Get(name).Squares, 10, random);
                network.Settle(state, random);
                right += state.SequenceEqual(Shape.Get(name).Squares) ? 1 : 0;
            }
        }

        Assert.True(right >= 290, $"Only {right} of 300");
    }

    [Fact]
    public void HoldsTheOppositeToo() => Assert.True(Remembering("X", "T", "L").IsSettled(Shape.Get("X").Squares.Select(s => !s).ToArray()));

    /// <summary>What the lesson and the guide say.</summary>
    [Fact]
    public void ItMattersHowDifferentTheyAre()
    {
        Assert.Equal(3, Holding("X", "T", "L"));
        Assert.Equal(4, Holding("X", "T", "L", "Heart", "H"));
        Assert.Equal(7, Holding("X", "T", "Frame", "Cross", "Rows", "Columns", "Checks"));
    }

    [Fact]
    public void ShapesAreAllThere()
    {
        Assert.All(Shape.All, s => Assert.Equal(Shape.Count, s.Squares.Count));
        Assert.Equal(Shape.All.Count, Shape.All.Select(s => s.Name).Distinct().Count());
    }

    [Fact]
    public void WithNothingToRememberNothingMoves() => Assert.True(Remembering().IsSettled(Shape.Get("X").Squares));
}
