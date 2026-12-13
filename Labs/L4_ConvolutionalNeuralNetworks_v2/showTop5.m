function showTop5(img, scores, classNames)
%SHOWTOP5 Show an image and its 5 highest class scores.
%   showTop5(img, scores, classNames) opens a new figure with the image and
%   a bar chart of the 5 highest scores, and prints them in the Command Window.
%   scores: the scores returned by classify; classNames: net.Layers(end).Classes.
%   Used in Part 1; no need to edit.
scores = scores(:);
[topScores, idx] = maxk(scores, 5);         % 5 highest scores and their positions
topNames = string(classNames(idx));

fprintf('Top 5 classes:\n');
for k = 1:5
    fprintf('  %d. %-25s %.3f\n', k, topNames(k), topScores(k));
end

figure;
subplot(1, 2, 1);
imshow(img);
title(topNames(1), 'Interpreter', 'none');
subplot(1, 2, 2);
barh(flipud(topScores));
yticks(1:5);
yticklabels(flipud(topNames));
set(gca, 'TickLabelInterpreter', 'none');
xlim([0 1]);
xlabel('Score');
title('Top 5 scores');
end
