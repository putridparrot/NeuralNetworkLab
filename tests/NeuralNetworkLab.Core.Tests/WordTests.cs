using System.Text.Json;
using NeuralNetworkLab.Language;
using NeuralNetworkLab.Training;

namespace NeuralNetworkLab.Core.Tests;

/// <summary>Learning numbers for words from the sentences they're in.</summary>
public class WordTests
{
    [Theory]
    [InlineData(WordKind.Animal)]
    [InlineData(WordKind.Food)]
    [InlineData(WordKind.Vehicle)]
    public void WordsUsedAlikeEndUpTogether(WordKind madeUp)
    {
        const int seeds = 5;
        var sessions = Enumerable.Range(1, seeds).Select(seed => new WordTrainingSession(new WordSpec(madeUp, seed))).ToArray();
        Assert.All(sessions, s => Assert.InRange(WordTrainingSession.WithTheirOwn(s.Current.Network, madeUp), 0, 15)); // by luck
        foreach (var steps in new[] { 1500, 4500 }) // and they stay there
        {
            foreach (var session in sessions)
            {
                session.Step(steps);
                Assert.InRange(WordTrainingSession.WithTheirOwn(session.Current.Network, madeUp), 29, 33);
                Assert.InRange(session.Current.Loss, 1, WordTrainingSession.CommonnessLoss(madeUp) / 2);
            }

            // now and then a group passes close to another, so not quite every time
            Assert.True(sessions.Average(s => WordTrainingSession.WithTheirOwn(s.Current.Network, madeUp)) >= 32);
            Assert.InRange(sessions.Count(s => WordSentences.Kind(WordTrainingSession.Closest(s.Current.Network, WordSentences.MadeUp).First(), madeUp) == madeUp), seeds - 1, seeds);
        }
    }

    [Fact]
    public void ItSharesItsGuessAmongWordsThatWouldFit()
    {
        using var session = new WordTrainingSession(new WordSpec());
        session.Step(3000);
        var said = session.Current.Network.Guess(WordTrainingSession.Around(["the", "cat", "drinks", "milk"], 3));
        var likeliest = Enumerable.Range(0, said.Length).OrderByDescending(i => said[i]).Take(4).Select(i => WordSentences.Words[i]).Order();
        Assert.Equal(["juice", "milk", "tea", "water"], likeliest);
        Assert.All(likeliest, w => Assert.InRange(said[WordTrainingSession.Place(w)], 0.1, 0.4));
    }

    [Fact]
    public void TheSentencesAreMadeOfTheWords()
    {
        var random = new Random(1);
        foreach (var use in WordSentences.MadeUpKinds)
        {
            var sentences = Enumerable.Range(0, 2000).Select(_ => WordSentences.Write(random, use)).ToArray();
            Assert.Equal(WordSentences.Words.Where(w => w != WordSentences.Nothing).Order(), sentences.SelectMany(s => s).Distinct().Order());
        }

        Assert.Equal((50, 33), (WordSentences.Words.Distinct().Count(), WordTrainingSession.Grouped.Count));
        Assert.Equal([WordSentences.Nothing, "the", "drinks", "milk"], WordTrainingSession.Around(["the", "cat", "drinks", "milk"], 1).Select(i => WordSentences.Words[i]));
    }

    [Fact]
    public void ItCarriesOnFromWhereItWas()
    {
        using var first = new WordTrainingSession(new WordSpec(WordKind.Food));
        Assert.Null(first.Save()); // nothing learnt yet
        first.Step(1500);
        var saved = JsonSerializer.Deserialize<SavedRun>(JsonSerializer.Serialize(first.Save()))!;
        using var second = new WordTrainingSession(new WordSpec(WordKind.Food), saved);
        Assert.Equal(first.Current.Network.Embeddings.Values, second.Current.Network.Embeddings.Values);
        Assert.Equal((1500, first.Current.History.Count), (second.Current.Steps, second.Current.History.Count));
        second.Step(200);
        Assert.InRange(second.Current.Loss, 1, first.Current.Loss * 1.15);
        Assert.Throws<InvalidDataException>(() => new WordTrainingSession(new WordSpec(), saved with { Weights = [.. saved.Weights.Skip(1)] }));
    }
}
