function plotBoundary(mdl, X, y, titleText)
%PLOTBOUNDARY Plot P(class 1) and the 0.5 decision boundary of a 2-input classifier.
%   Works with fitglm (logistic regression) and fitcnet models trained on
%   classes 0 and 1. Used in Task 1.3; no need to edit.
x1 = linspace(min(X(:,1)) - 0.3, max(X(:,1)) + 0.3, 150);
x2 = linspace(min(X(:,2)) - 0.3, max(X(:,2)) + 0.3, 150);
[G1, G2] = meshgrid(x1, x2);   % plotting grid only, not training data
G = [G1(:), G2(:)];
if isa(mdl, 'ClassificationNeuralNetwork')
    [~, score] = predict(mdl, G);
    P = score(:, mdl.ClassNames == 1);   % probability of class 1
else
    P = predict(mdl, G);                 % fitglm returns P(class 1)
end
P = reshape(P, size(G1));
contourf(G1, G2, P, 20, 'LineStyle', 'none');
caxis([0 1]); colorbar; hold on;
h0 = scatter(X(y == 0,1), X(y == 0,2), 18, 'k', 'o', 'filled');
h1 = scatter(X(y == 1,1), X(y == 1,2), 24, 'w', '^', 'filled', 'MarkerEdgeColor', 'k');
[~, hB] = contour(G1, G2, P, [0.5 0.5], 'r-', 'LineWidth', 2);
hold off; axis equal tight;
xlabel('x_1'); ylabel('x_2'); title(titleText);
legend([h0 h1 hB], 'Class 0', 'Class 1', 'Boundary', 'Location', 'southoutside', ...
    'Orientation', 'horizontal');
end
