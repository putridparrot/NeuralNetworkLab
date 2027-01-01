using NeuralNetworkLab.Datasets;

namespace NeuralNetworkLab.Concepts;

/// <summary>What's going on in an experiment, for the "About this" card.</summary>
/// <param name="Data">Where the examples come from.</param>
/// <param name="Doing">What the network is given, and what it has to give back.</param>
/// <param name="Expect">What to look for once it's running. The numbers are for the settings the app starts with.</param>
/// <param name="Try">Something worth changing.</param>
public sealed record Guide(string Title, string Data, string Doing, string Expect, string Try);

public static class GuideLibrary
{
    private const string MadeUp = "The app makes the points up at random; nothing is downloaded. ";
    private const string Held = " Some are held back to test on, and the network never learns from those.";
    private const string Colours = "It's given a point's position, x₁ (across) and x₂ (up), and answers with how likely the point is to be blue. It's never told the rule, only shown points and their colours.";
    private const string CurveDoing = "It's given x and has to answer with the height, y. There's no right or wrong colour here, only how far off it is, so the score is the loss.";

    public static Guide For(ProblemKind problem) => problem switch
    {
        ProblemKind.Circles => new("Circle in a ring",
            MadeUp + "Blue points are scattered in a circle in the middle and orange ones in a ring around it, with a gap between." + Held,
            Colours,
            "The background is its answer everywhere. It starts as a vague wash, then a blue patch forms and closes in around the blue points. It's usually solved in 20 to 50 epochs. The neurons in the first layer show straight edges, and the next layer combines them into a rounded shape.",
            "Remove both hidden layers: it never gets much past 65%, because one straight line can't go round a circle."),
        ProblemKind.Xor => new("XOR quadrants",
            MadeUp + "The square is cut into four. Points in two opposite corners are blue and the other two corners are orange." + Held,
            Colours,
            "Two blue corners and two orange ones appear, meeting near the middle. It's usually solved in 15 to 50 epochs. Sometimes it gets three corners right first and has to work out the fourth.",
            "Remove the hidden layers and it does no better than guessing. Then add the input x₁x₂, and one neuron can do it."),
        ProblemKind.Blobs => new("Blobs",
            MadeUp + "Each colour is a loose cluster of points around its own centre." + Held,
            "It's given a point's position and says which cluster it belongs to. With more than two classes there's an output for each colour.",
            "This is the easy one. Two clusters are solved almost at once and four in about 6 epochs, with nearly straight borders between the colours.",
            "Set Classes to 4, or turn the noise up until the clusters overlap. Then nothing can get every point right."),
        ProblemKind.Spirals => new("Spirals",
            MadeUp + "Each colour is an arm winding out from the middle, wrapped around the others." + Held,
            "It's given a point's position and says which arm it's on. Points close together can be on different arms, so the border has to wind between them.",
            "This is the hard one. The loss falls, sticks, then falls again as it finds another bend. The network the app starts with needs hundreds of epochs and often doesn't manage it at all.",
            "Set the speed to Fastest and give it more to work with: two layers of 16 usually do it in 100 to 400 epochs."),
        ProblemKind.Moons => new("Two moons",
            MadeUp + "Each colour is a crescent, and the two hook around each other." + Held,
            Colours,
            "A nearly straight border appears first and gets most points right. Then it slowly bends into an S to catch the tips of the crescents. The last few points can take anything from 40 to several hundred epochs.",
            "Use 60 points with the noise at 0.28 and watch the two loss lines part. That's overfitting."),
        ProblemKind.Sine => new("Sine wave",
            MadeUp + "They lie along a smooth wave, each moved up or down a little by the noise." + Held,
            CurveDoing,
            "The line starts nearly flat, tilts, then bends into the wave one hump at a time. It's usually close after 60 to 200 epochs.",
            "Add the input sin πx, or remove the hidden layers: without them it can only draw a straight line."),
        ProblemKind.Step => new("Step",
            MadeUp + "They lie on three flat levels with sudden jumps between, each moved up or down a little by the noise." + Held,
            CurveDoing,
            "It makes gentle slopes first, then sharpens them into jumps. That needs large weights, which take a while to grow, so expect 300 to 500 epochs. The corners stay slightly rounded.",
            "Change the activations to ReLU and compare the corners."),
        ProblemKind.Polynomial => new("Polynomial",
            MadeUp + "They follow a cubic curve (x³ and x), each moved up or down a little by the noise." + Held,
            CurveDoing,
            "It finds the overall slope, then the bump and the dip. It's usually close after 75 to 250 epochs.",
            "Take neurons away. How few can still make both bends?"),
        ProblemKind.NoisyLine => new("Straight line",
            MadeUp + "They lie along a straight line, each moved up or down a little by the noise." + Held,
            CurveDoing,
            "It's close within a few epochs. The loss never reaches 0, because the noise can't be predicted.",
            "Remove the hidden layers. One neuron is all a straight line needs: its weight is the slope and its bias is the height. Then press Use it and ask it for a y."),
        ProblemKind.Table => new("Table you type in",
            "You type the examples in. It starts with a 1-bit adder: add A, B and a carry, and give back the sum and the new carry.",
            "It's given the inputs in a row and has to give back that row's outputs. All it knows is the rows in the table.",
            "The network's answers fill in beside each row, with a tick when they're right. The adder usually takes 50 to 300 epochs. Carry out comes first, because Sum is the harder of the two.",
            "Change one answer in the table and watch it learn the exception. Everything here is learnt by heart: no rows are held back to test on."),
        ProblemKind.Csv => new("CSV file",
            "Your file, one example to a row. It stays on this computer. Until you choose one there are 344 real penguins, measured near Palmer Station in Antarctica: the length and depth of the bill, flipper length and weight.",
            "It's given the columns you choose as inputs and has to work out the answer column. Numbers are scaled so that grams and millimetres count alike, a column of words becomes an input for each word, and gaps are filled with the average. It never learns from the rows held back to test on.",
            "Compare the score with the one for guessing, just below it: that's the bar to beat. The penguins usually pass 95% within 10 epochs. Real files are harder, and often no network can get them all, because the answer isn't in the columns.",
            "Make body_mass_g the answer and see how close it gets in grams. Then take inputs away one at a time, to find out which ones matter."),
        ProblemKind.Forecast => new("Forecast from a CSV file",
            "Your file, with something measured over and over: sales by month, visitors by day. It stays on this computer. Until you choose one there is the carbon dioxide in the air at Mauna Loa in Hawaii, in parts per million, measured every month since 1974 by NOAA, a US government agency. There's a second example too: bikes hired each day in Washington, D.C., with the weather and the day of the week.",
            "It's given the last few values and has to work out the next one. It learns from the earlier part of the file and is tested on the latest part, as a real forecast would be. It doesn't see the date, or any other column unless you choose it under Other columns.",
            "Compare its error with the ones for not learning, just below it. Carbon dioxide rises and falls once a year, because plants take it in as they grow, and climbs a little every year. The network is usually about 0.33 out after 50 epochs. Saying the same as last month is 1.21 out, but adding last year's change is only 0.40 out, so that's the bar to beat.",
            "Untick Learn from the changes. The latest values are higher than any it learnt from, and its forecasts fall far short. Then set Look back to 2, so it can't see last year. Turn on Memory to have it read the values one at a time: here it does about as well, not better. Or try Bike hire: it's about 720 bikes out after 50 epochs, and about 820 with the other columns set to Not used. In real use it would only have a weather forecast to go on, so it would do a little worse."),
        _ => Gate(problem)
    };

    public static readonly Guide Steps = new("Step through",
        "The examples and the network are copies of the Lab's, or a tiny XOR network if you choose it. Nothing here changes your run.",
        "One round of learning on one example. The four stages are the same ones that happen thousands of times when you press Run in the Lab.",
        "The numbers in one stage carry on into the next. At the end, the loss on this example should be a little lower than before. If it went up, the learning rate was too big a step.",
        "Choose the tiny network and check a sum or two with a calculator.");

    public static readonly Guide Sweep = new("Sweep",
        "It uses the problem and settings on the Lab page, or the ones on the Digits page. The examples are the same in every run unless the setting you're trying changes them. Your own run on those pages isn't touched.",
        "Each run trains a new network from scratch. The seed picks its starting weights and the order it sees the examples in, so two seeds are two rolls of the dice. Every value gets the same seeds, which makes it a fair contest.",
        "Dots in a tight bunch mean a setting you can rely on, and dots spread out mean a lot depends on luck. When two rows overlap, a single run could have told you either was better. The verdict calls a winner only when the gap is bigger than luck is likely to explain, which would be wrong about 1 time in 20 for each pair.",
        "Sweep Neurons in each layer on Two moons with 3 seeds, then 20. See whether the verdict changes.");

    public static readonly Guide Compare = new("Compare",
        "It takes two experiments you've saved, or a saved one and what's on the Lab page now. Your own run on the Lab page isn't touched.",
        "Only the settings are used, not what was learnt before, so each run trains a new network from scratch. Both experiments get the same seeds: the same rolls of the dice for their starting weights and the order they see the examples in.",
        "The table shows only the settings that differ. The verdict calls a winner only when the gap is bigger than luck is likely to explain. If more than one setting differs, it can't say which of them made the difference. Some pairs can't be scored against each other at all, such as two different problems, and it says so.",
        "Save an experiment, change just one thing, such as the activation, and save it under another name. Compare the two and see whether the change was worth it.");

    public static readonly Guide Digits = new("Handwritten digits",
        "Real handwriting, collected for research and shared by the UCI Machine Learning Repository: 3,823 digits to learn from and 1,797 to test on, written by different people. They come with the app. Each was scanned and shrunk to 8×8 grey squares.",
        "It's given 64 numbers, how dark each square is, and answers with ten, how likely each digit is. It doesn't know what a line or a loop is, or even which squares are next to each other, unless you turn on Filters.",
        "The test score passes 90% within a few epochs, then creeps up to about 96%, or nearer 98% with 16 filters. The weight pictures start as random specks and pick up faint patterns. Your own drawings go wrong more often than the score suggests. When one does, say what it is and train a little further.",
        "Set Hidden layers to 0. It still does well, and each weight picture becomes a rough stencil of its digit. Then set Filters to 16 and see what changes.");

    public static readonly Guide Fool = new("Fool the digit reader",
        "The 1,797 test digits, which the network never trained on, or a drawing of your own. The network is the one from Recognise them.",
        "Backpropagation normally says which way to move each weight to make the answer better. Here it says which way to move each pixel to make the answer you ask for more likely. The app changes the picture a little that way and looks again, until the network says it. Then it trims the change to just enough.",
        "After about 20 epochs, it can nearly always be fooled. Changing each pixel by about 4% on average is usually enough, and a random change of the same size hardly ever works. These pictures have only 64 pixels, so you can see the change if you look. In a large photo it can be too small to see.",
        "Drag How much of the change up to 150%. The network is now quite sure of its wrong answer, though you can usually still read the digit.");

    public static readonly Guide DigitMap = new("Squeeze and redraw",
        "The same 3,823 handwritten digits as the other view, with 1,797 more to test on. Here the network is never told which digit is which.",
        "It's given a picture as 64 numbers, squeezes it into two, and has to draw the same 64 again from those. The right answer is the picture itself.",
        "The digits start in one clump and spread into groups, though nothing told it there were any groups to find. Some never quite come apart, usually the 5s, 8s and 9s. The redrawn digits are smudged, because two numbers can't hold much. The test loss is about 0.038 after 20 epochs, about half that of always drawing the average digit.",
        "Move from one group to another and watch one digit turn into the next. Then set Numbers to 8: the loss falls to less than half, but there's no longer a flat map to look at.");

    public static readonly Guide Diffusion = new("Draw from noise",
        "The same 3,823 handwritten digits as the other views, with noise made up by the app. The test digits are only used for What it learns from.",
        "It's given a digit with noise on it, how much noise there is, and which digit it is. It has to answer with the clean picture. To draw, it's given nothing but noise. The drawing moves a little way towards its answer, and it's asked again, 50 times over.",
        "After about 1,000 batches, which takes a few seconds, the drawings are clearly digits. They go on getting more varied for several thousand more, but never as varied as real handwriting. The closest real digit is usually similar but not the same, so it isn't only copying.",
        "Set Goes to 1. The drawings turn greyer, and other noise hardly changes them: with one go it can only draw an average.");

    public static readonly Guide Play = new("Learn to play",
        "There isn't any. The network makes its own examples by playing: a ball falls, drifting and bouncing off the walls, and the bat has to be under it when it lands.",
        "It's given four numbers: where the ball is, across and down, which way it's drifting, and where the bat is. It answers with what it expects each move to lead to, from −1 for a miss to 1 for a catch. The only reward comes when the ball lands.",
        "Moving at random catches 28% of games. After 500 games it usually catches 80% or more, and after 1,000 nearly all of them. The background shows its hopes spreading up from the bottom of the board, because the last moves are the first it understands.",
        "Set Value of later to 0 and reset. It cares only about its very next move, so it seldom catches much more than half.");

    public static readonly Guide Remember = new("Remember shapes",
        "The shapes were drawn for this app, and you can add your own. They're 8 by 8 squares, each on or off. Your own are kept until you forget them or close the app.",
        "There's one neuron for each square, joined to all 63 others. To remember a shape, it strengthens the links between squares that match and weakens the rest. To recall one, the neurons take turns: each adds up what the others tell it, and switches on or off to suit.",
        "With three shapes, it nearly always repairs one that has had 10 of its 64 squares changed. It holds seven or more if they're very different, but shapes that are alike blur together from about five.",
        "Click a shape and press Inside out. It's already settled, with nothing for Run to do, because the links only say which squares match.");

    public static readonly Guide Words = new("Words as numbers",
        "Short sentences that the app makes up as it goes, such as \"the cat drinks milk\", from 49 words. They're far simpler than real writing, so that two numbers a word are enough.",
        "One word is hidden, and it has to guess which from up to two words on each side. All it knows about a word is its two numbers. They start at random, and training nudges them along with the weights, whichever way makes the guesses better. Nobody tells it which words are animals or foods.",
        "The words start scattered. Within about 1,000 batches they gather into tight groups, because words that fit the same gaps do best with nearly the same numbers. The loss settles at about 1.3 and not 0: a cat may drink any of four things, and there's no telling which.",
        "Change what wug is used as and run it again. Then press Other start: the groups land in new places, but the same words are together.");

    /// <param name="text">The training text's id, or anything else for the user's own.</param>
    public static Guide Gpt(string text) => new("Tiny GPT",
        text switch
        {
            "chat" => "A page of short questions and answers, written for this app. It's all the model ever sees.",
            "rhymes" => "Traditional nursery rhymes, long out of copyright. They're all the model ever sees.",
            "alice" => "The opening of Alice's Adventures in Wonderland by Lewis Carroll (1865), long out of copyright. It's all the model ever sees.",
            _ => "The text you paste in. It stays on this computer, and it's all the model ever sees."
        },
        "It's shown a stretch of the text and has to guess the next character, thousands of times over. To write, it guesses one, adds it to the end, and guesses again.",
        text == "chat"
            ? "Noise at first, then word-like scraps, then whole lines. After about 1,500 steps it gives sensible answers to questions that are in its text, and odd ones to anything else."
            : "Noise at first, then letters in likely proportions, then word-like scraps and real words. It picks up the look of the text long before the sense.",
        "Move the temperature from 0 to 2 and ask the same thing each time.");

    private static Guide Gate(ProblemKind gate)
    {
        var (rule, needsLayer) = gate switch
        {
            ProblemKind.GateNot => ("1 when its input is 0, and 0 when it's 1", false),
            ProblemKind.GateAnd => ("1 only when both inputs are 1", false),
            ProblemKind.GateOr => ("1 when either input is 1, or both are", false),
            ProblemKind.GateNand => ("0 only when both inputs are 1: the opposite of AND", false),
            ProblemKind.GateNor => ("1 only when both inputs are 0: the opposite of OR", false),
            ProblemKind.GateXor => ("1 when the inputs are different", true),
            _ => ("1 when the inputs are the same: the opposite of XOR", true)
        };
        var not = gate == ProblemKind.GateNot;
        return new Guide($"{Problem.Name(gate)} gate",
            $"There's nothing random here: the {(not ? "two" : "four")} rows of the gate's truth table are all the examples there are. The answer is {rule}.",
            $"It's given {(not ? "one input, 0 or 1," : "two inputs, each 0 or 1,")} and has to answer 0 or 1. The marked points are the rows of the table, and the background is what it would say for the values between.",
            needsLayer
                ? "The 1s are in opposite corners, so it has to make a band or two separate patches. It usually takes 15 to 45 epochs. Now and then it settles with one row wrong and stays there: press New beside Seed to try another start."
                : not ? "One border between 0 and 1, usually within a few epochs. After that it only grows surer of its answers."
                    : "One border appears, with the 1s on one side and the 0s on the other, usually within 40 epochs. After that it only grows surer of its answers.",
            needsLayer
                ? "Remove the hidden layers. It never gets every row right, because no single straight line can separate opposite corners."
                : "Remove the hidden layers. A single neuron can still do it, though it takes longer.");
    }
}
