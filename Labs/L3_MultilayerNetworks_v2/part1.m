%% Part 1: from one neuron to a network
% Name, group:
%
% Write your code under each heading and run it with Run Section.
% The lab folder must be MATLAB's Current Folder.
assert(isfile(fullfile('data', 'wedge_2d.csv')), ...
    'Set the lab folder as the Current Folder.');
Dw = readmatrix(fullfile('data', 'wedge_2d.csv'));
Xw = Dw(:,1:2);   % 200-by-2: inputs x1, x2 (one point per row)
yw = Dw(:,3);     % class 0 or 1

%% 1.1 Paper calculation (write only the results here)
% (a) p =
% (b) p with ReLU hidden neurons =
% (c) number of parameters =

%% 1.2 Your prediction (write it BEFORE training anything)
% Logistic regression:
% 2 hidden neurons:
% 50 hidden neurons:

%% 1.3 Train and compare


%% Answers
% 1.3 Training accuracy: logistic =      , 2 neurons =      , 50 neurons =
% 1.3 Answers:
