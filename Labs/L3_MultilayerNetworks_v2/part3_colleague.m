%% Handwritten digit recognition with a neural network
% A colleague's script. Their conclusion:
% "Our network recognizes handwritten digits with almost 100% accuracy."


% Load the data
M = load(fullfile('data', 'mnist_digits.mat'));
Xtrain = double(M.XtrainDigits) / 255;   % 4000 training images, one per row, pixels 0-1
ytrain = double(M.ytrainDigits);          % digits 0-9
Xval   = double(M.XvalDigits) / 255;      % 1000 validation images
yval   = double(M.yvalDigits);
Xtest  = double(M.XtestDigits) / 255;     % 1000 test images
ytest  = double(M.ytestDigits);

%% Look at some digits
figure;
for k = 1:12
    subplot(3, 4, k);
    imagesc(reshape(Xtrain(k,:), 28, 28)); % Reshape row as 28x28 image and plot
    colormap(gray); axis image off;
    title(sprintf('%d', ytrain(k)));
end

%% Find the best network size
sizes = [20 50];
accuracies = zeros(size(sizes));
for i = 1:numel(sizes)
    mdl = fitcnet(Xtrain, ytrain, 'LayerSizes', sizes(i), 'IterationLimit', 200);
    accuracies(i) = mean(predict(mdl, Xtest) == ytest);
end
[~, best] = max(accuracies);
fprintf('Best size: %d neurons\n', sizes(best));

%% Final network
mdl = fitcnet(Xtrain, ytrain, 'LayerSizes', sizes(best), 'IterationLimit', 200);
accuracy = mean(predict(mdl, Xtrain) == ytrain);
fprintf('Accuracy of the final network: %.1f%%\n', 100*accuracy);
