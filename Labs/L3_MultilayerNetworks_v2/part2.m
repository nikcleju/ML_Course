%% Part 2: three classes, wheat seeds
% Name, group:
%
% Write your code under each heading and run it with Run Section.
% The lab folder must be MATLAB's Current Folder.
mySeed = NaN;   % put here a random seed number
assert(~isnan(mySeed), 'Set mySeed to your seed number.');
assert(isfile(fullfile('data', 'seeds_lab.csv')), ...
    'Set the lab folder as the Current Folder.');
S = readmatrix(fullfile('data', 'seeds_lab.csv'));
% Columns 1-7: area, perimeter, compactness, kernel length, kernel width,
%              asymmetry coefficient, groove length
% Column 8:    variety (1 = Kama, 2 = Rosa, 3 = Canadian)
% Column 9:    split (1 = training, 2 = validation, 3 = test)
% Column 10:   source row (identifier only)

% Training, validation and test rows (column 9), measurements and variety
Xtrain = S(S(:,9) == 1, 1:7);   ytrain = S(S(:,9) == 1, 8);
Xval   = S(S(:,9) == 2, 1:7);   yval   = S(S(:,9) == 2, 8);
Xtest  = S(S(:,9) == 3, 1:7);   ytest  = S(S(:,9) == 3, 8);

%% 2.1 Check the data, baseline


%% 2.2 A first network


%% 2.3 Same network, different random starts


%% 2.4 Choose the size, test once


%% Answers
% 2.1 Baseline variety:     validation accuracy:
% 2.2 Validation accuracy:
% 2.2 Answers:
% 2.3 Seeds tried:
% 2.3 Validation accuracy, standardized:
% 2.3 Validation accuracy, raw:
% 2.3 Answers:
% 2.4 Size:        1      3      10      50
% 2.4 Training:
% 2.4 Validation:
% 2.4 bestSize =      because
% 2.4 Test accuracy:      test baseline:
% 2.4 Answers:
