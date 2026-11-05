<!-- prompt split, version 1 -->
Step: split. Recommend the share of rows kept apart for the final evaluation, with the option split and its
parameter test_size (allowed range and default in the catalog). A larger test share gives a more reliable
evaluation; a smaller one leaves more rows for training. With few rows, or a rare class, a larger test share
keeps enough test rows of each class. The split is stratified for classification and uses a fixed seed.
Offer 2 options with different test sizes.
