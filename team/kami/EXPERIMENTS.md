# Приложение: все численные сравнения экспериментов

Актуализировано 13 декабря 2026 года. [Основной полный отчёт](RAPORT.md).

Таблицы ниже перенесены целиком из сохранённых сравнений, без удаления неудачных строк. Числа округлены только для отображения; CSV по ссылке содержит исходную точность. `original` и `alternate` используют одни и те же 2000 ответов с разными частями по точкам. Отсутствие строки на втором разбиении не означает успешную повторную проверку.

Исторические `unchanged`, `production`, `baseline`, `current` и `candidate` обозначают состояние на соответствующем этапе. Текущая основная версия — `nonlinear_transfer_ensemble`, 0,482862 / 0,481725. Значения `pets`/`chocolate` — ошибки сегментов, `overall`/`log_mae` — общая ошибка, если таблица не задаёт иное. WAPE, within_30pct и вероятности в исходных таблицах выражены долями, если в названии поля не указаны проценты.

## 1. Модель в основном конвейере: старт и принятые компоненты

Источник: [reports/models/comparison.csv](xcelerate-metrix/reports/models/comparison.csv). Строк: **8**.

| method | n_pairs | n_positive_actual | log_mae | error_factor | wape | within_30pct | prediction_to_actual | actual_total | predicted_total |
|---|---|---|---|---|---|---|---|---|---|
| starter | 2000 | 1946 | 0.959002 | 2.609092 | 0.977872 | 0.162898 | 1.417219 | 27630.500000 | 39158.457900 |
| group_calibration | 2000 | 1946 | 0.629156 | 1.876026 | 0.671064 | 0.275951 | 0.575196 | 27630.500000 | 15892.962279 |
| catboost_compact | 2000 | 1946 | 0.538674 | 1.713733 | 0.598945 | 0.317061 | 0.696817 | 27630.500000 | 19253.394385 |
| catboost_collaborative | 2000 | 1946 | 0.507519 | 1.661164 | 0.530443 | 0.340185 | 0.765976 | 27630.500000 | 21164.297827 |
| catboost_items | 2000 | 1946 | 0.508948 | 1.663540 | 0.529600 | 0.341727 | 0.729476 | 27630.500000 | 20155.790869 |
| catboost_smooth | 2000 | 1946 | 0.509669 | 1.664741 | 0.543375 | 0.332477 | 0.775016 | 27630.500000 | 21414.068783 |
| catboost_ensemble | 2000 | 1946 | 0.505196 | 1.657311 | 0.529775 | 0.339157 | 0.752583 | 27630.500000 | 20794.245433 |
| nonlinear_transfer_ensemble | 2000 | 1946 | 0.482862 | 1.620706 | 0.501235 | 0.358171 | 0.769286 | 27630.500000 | 21255.749852 |

## 2. Очистка: старт и очищенная история

Источник: [reports/cleaning/baseline_comparison.csv](xcelerate-metrix/reports/cleaning/baseline_comparison.csv). Строк: **2**.

| method | n_pairs | n_positive_actual | log_mae | error_factor | wape | within_30pct | prediction_to_actual | actual_total | predicted_total |
|---|---|---|---|---|---|---|---|---|---|
| organizer_starter | 2000 | 1946 | 0.959002 | 2.609092 | 0.977872 | 0.162898 | 1.417219 | 27630.500000 | 39158.457900 |
| same_method_after_primary_cleaning | 2000 | 1946 | 0.959002 | 2.609092 | 0.977872 | 0.162898 | 1.417219 | 27630.500000 | 39158.457900 |

## 3. Ранние гипотезы кормов и шоколада

Источник: [reports/focus_groups/hypothesis_comparison.csv](xcelerate-metrix/reports/focus_groups/hypothesis_comparison.csv). Строк: **14**.

| name | log_mae | wape | pets | chocolate |
|---|---|---|---|---|
| item_money | 0.508948 | 0.529600 | 0.662157 | 0.554904 |
| item_full | 0.510960 | 0.525059 | 0.653952 | 0.568302 |
| group_specialist | 0.516432 | 0.530022 | 0.676473 | 0.574569 |
| shallow | 0.511139 | 0.535723 | 0.660923 | 0.551769 |
| cf_offset | 0.510718 | 0.502825 | 0.656876 | 0.569663 |
| focus_weight | 0.509562 | 0.529472 | 0.663230 | 0.545059 |
| smooth_loss | 0.509669 | 0.543375 | 0.658252 | 0.542087 |
| history_transfer | 0.506505 | 0.541280 | 0.657801 | 0.545188 |
| history_wide | 0.509422 | 0.525174 | 0.660455 | 0.557985 |
| hurdle | 0.511850 | 0.527548 | 0.658750 | 0.552349 |
| base_item | 0.505507 | 0.526211 | 0.656596 | 0.549170 |
| base_history | 0.505826 | 0.535259 | 0.655976 | 0.546117 |
| base_item_huber | 0.505196 | 0.529775 | 0.655510 | 0.544786 |
| base_item_history | 0.504658 | 0.529939 | 0.655850 | 0.546647 |

## 4. Регуляризованные калибровки SKU, масштаба и сетей

Источник: [reports/calibration_check/comparison.csv](xcelerate-metrix/reports/calibration_check/comparison.csv). Строк: **8**.

| split | method | log_mae | wape | pets_log_mae | chocolate_log_mae |
|---|---|---|---|---|---|
| original | unchanged | 0.505196 | 0.529775 | 0.655510 | 0.544786 |
| original | sku_only | 0.506413 | 0.528581 | 0.657055 | 0.549325 |
| original | sku_size | 0.506376 | 0.525039 | 0.658328 | 0.547868 |
| original | sku_network | 0.506404 | 0.524087 | 0.656143 | 0.550191 |
| alternate | unchanged | 0.503213 | 0.525240 | 0.659318 | 0.545107 |
| alternate | sku_only | 0.504119 | 0.524052 | 0.662007 | 0.546949 |
| alternate | sku_size | 0.504120 | 0.514130 | 0.661203 | 0.547760 |
| alternate | sku_network | 0.503581 | 0.510127 | 0.659335 | 0.546933 |

## 5. Другие семейства моделей

Источник: [reports/model_zoo/comparison.csv](xcelerate-metrix/reports/model_zoo/comparison.csv). Строк: **18**.

| split | method | log_mae | wape | pets | chocolate |
|---|---|---|---|---|---|
| original | lightgbm_base | 0.508857 | 0.545318 | 0.672498 | 0.546310 |
| original | blend_lightgbm_base | 0.503484 | 0.535256 | 0.661385 | 0.541894 |
| original | lightgbm_wide | 0.510393 | 0.532657 | 0.674036 | 0.551116 |
| original | blend_lightgbm_wide | 0.504078 | 0.528977 | 0.660877 | 0.545244 |
| original | xgboost_wide | 0.512541 | 0.545571 | 0.670395 | 0.559208 |
| original | blend_xgboost_wide | 0.501342 | 0.531850 | 0.655572 | 0.544404 |
| original | hist_gradient | 0.506895 | 0.526935 | 0.675125 | 0.543555 |
| original | blend_hist_gradient | 0.502201 | 0.525852 | 0.661427 | 0.540998 |
| original | extra_trees | 0.521862 | 0.550935 | 0.680279 | 0.567323 |
| original | blend_extra_trees | 0.509293 | 0.538403 | 0.660499 | 0.551761 |
| alternate | xgboost_wide | 0.518273 | 0.561037 | 0.693360 | 0.551950 |
| alternate | blend_xgboost_wide | 0.503692 | 0.536615 | 0.669886 | 0.539951 |
| alternate | hist_gradient | 0.510291 | 0.545047 | 0.695268 | 0.544698 |
| alternate | blend_hist_gradient | 0.502033 | 0.532331 | 0.672912 | 0.540307 |
| original | svr | 0.526330 | 0.561275 | 0.688653 | 0.567882 |
| original | blend_svr | 0.507017 | 0.537382 | 0.664738 | 0.550107 |
| original | mlp | 0.526522 | 0.541256 | 0.698960 | 0.563862 |
| original | blend_mlp | 0.508570 | 0.528438 | 0.671131 | 0.548335 |

## 6. Подробная история и факторизация

Источник: [reports/history_refinement/comparison.csv](xcelerate-metrix/reports/history_refinement/comparison.csv). Строк: **34**.

| split | method | log_mae | pets | chocolate |
|---|---|---|---|---|
| original | rich_history | 0.508595 | 0.653123 | 0.555036 |
| original | blend_rich_history | 0.504877 | 0.651266 | 0.547775 |
| original | wide_history | 0.511536 | 0.666850 | 0.560496 |
| original | blend_wide_history | 0.506068 | 0.658936 | 0.549708 |
| original | all_existing | 0.510502 | 0.658570 | 0.553615 |
| original | blend_all_existing | 0.505984 | 0.654969 | 0.547887 |
| original | history_huber | 0.511332 | 0.665674 | 0.538849 |
| original | blend_history_huber | 0.506708 | 0.659067 | 0.540065 |
| original | wide_regularized | 0.510896 | 0.666323 | 0.555287 |
| original | blend_wide_regularized | 0.505972 | 0.658470 | 0.547790 |
| original | combined_history | 0.505251 | 0.666886 | 0.546838 |
| original | blend_combined_history | 0.502286 | 0.657647 | 0.543560 |
| original | factor_views | 0.506781 | 0.665739 | 0.547649 |
| original | blend_factor_views | 0.504128 | 0.658682 | 0.544861 |
| original | wide_factor_views | 0.506066 | 0.660221 | 0.556417 |
| original | blend_wide_factor_views | 0.503125 | 0.655740 | 0.548628 |
| alternate | combined_history | 0.504078 | 0.673389 | 0.554238 |
| alternate | blend_combined_history | 0.500691 | 0.663684 | 0.546641 |
| alternate | rich_history | 0.507017 | 0.672247 | 0.555994 |
| alternate | blend_rich_history | 0.502658 | 0.663028 | 0.548037 |
| alternate | factor_views | 0.500389 | 0.662616 | 0.538097 |
| alternate | blend_factor_views | 0.499753 | 0.659454 | 0.539674 |
| alternate | wide_factor_views | 0.506473 | 0.673533 | 0.556171 |
| alternate | blend_wide_factor_views | 0.502188 | 0.664740 | 0.547672 |
| original | production | 0.505196 | 0.655510 | 0.544786 |
| original | history_blend | 0.502286 | 0.657647 | 0.543560 |
| original | three_views_equal | 0.498177 | 0.655265 | 0.540569 |
| original | four_views_equal | 0.498609 | 0.658390 | 0.539976 |
| original | four_views_median | 0.500425 | 0.661089 | 0.541506 |
| alternate | production | 0.503213 | 0.659318 | 0.545107 |
| alternate | history_blend | 0.500691 | 0.663684 | 0.546641 |
| alternate | three_views_equal | 0.499858 | 0.668149 | 0.539876 |
| alternate | four_views_equal | 0.499992 | 0.671932 | 0.539102 |
| alternate | four_views_median | 0.500383 | 0.673869 | 0.539211 |

## 7. Специализированные исследования кормов

Источник: [reports/pet_refinement/comparison.csv](xcelerate-metrix/reports/pet_refinement/comparison.csv). Строк: **40**.

| split | method | overall | pets | chocolate |
|---|---|---|---|---|
| alternate | analog_combined | 0.503252 | 0.665097 | 0.541912 |
| alternate | blend_analog_combined | 0.499066 | 0.664367 | 0.539207 |
| alternate | transfer_reference | 0.504989 | 0.661426 | 0.545496 |
| alternate | blend_transfer_reference | 0.499935 | 0.663109 | 0.539834 |
| alternate | smoothed_hurdle | 0.498459 | 0.661152 | 0.539876 |
| alternate | blend_smoothed_hurdle | 0.497734 | 0.657525 | 0.539876 |
| alternate | robust_kernel | 0.515429 | 0.699401 | 0.548020 |
| alternate | blend_robust_kernel | 0.501222 | 0.679389 | 0.538170 |
| original | analog_general | 0.511256 | 0.663906 | 0.540903 |
| original | blend_analog_general | 0.502643 | 0.657604 | 0.538832 |
| original | analog_combined | 0.506875 | 0.659412 | 0.543462 |
| original | blend_analog_combined | 0.499586 | 0.654051 | 0.538946 |
| original | transfer_reference | 0.507208 | 0.656058 | 0.545450 |
| original | blend_transfer_reference | 0.500077 | 0.653127 | 0.540086 |
| original | joint_launches | 0.524355 | 0.686643 | 0.575193 |
| original | blend_joint_launches | 0.501922 | 0.655828 | 0.550831 |
| original | pet_joint_specialist | 0.507143 | 0.700094 | 0.540569 |
| original | blend_pet_joint_specialist | 0.499104 | 0.659900 | 0.540569 |
| original | category_interactions | 0.504385 | 0.660556 | 0.547133 |
| original | blend_category_interactions | 0.498740 | 0.654402 | 0.541566 |
| original | asymmetric | 0.505100 | 0.663322 | 0.546049 |
| original | blend_asymmetric | 0.498738 | 0.656464 | 0.539427 |
| original | ctr_rich | 0.506441 | 0.667865 | 0.547649 |
| original | blend_ctr_rich | 0.499739 | 0.659260 | 0.541085 |
| original | smoothed_hurdle | 0.499421 | 0.661486 | 0.540569 |
| original | blend_smoothed_hurdle | 0.498063 | 0.654694 | 0.540569 |
| original | robust_kernel | 0.513975 | 0.694466 | 0.559987 |
| original | blend_robust_kernel | 0.498327 | 0.669190 | 0.543204 |
| original | previous_best | 0.498177 | 0.655265 |  |
| original | production_pet | 0.498226 | 0.655510 |  |
| original | analog_pet_pair | 0.497777 | 0.653264 |  |
| original | transfer_pet_pair | 0.497715 | 0.652953 |  |
| original | pet_three_views | 0.497578 | 0.652270 |  |
| alternate | previous_best | 0.499858 | 0.668149 |  |
| alternate | production_pet | 0.498092 | 0.659318 |  |
| alternate | analog_pet_pair | 0.498208 | 0.659898 |  |
| alternate | transfer_pet_pair | 0.497994 | 0.658827 |  |
| alternate | pet_three_views | 0.498126 | 0.659485 |  |
| original | balanced_pet_candidate | 0.497735 | 0.653053 | 0.540569 |
| alternate | balanced_pet_candidate | 0.497722 | 0.657469 | 0.539876 |

## 8. Линейный перенос и адаптация источника

Источник: [reports/domain_adaptation/comparison.csv](xcelerate-metrix/reports/domain_adaptation/comparison.csv). Строк: **28**.

| split | method | log_mae | Импульс | Шоколад плиточный | Снеки | Корма для животных | Напитки и энергетики |
|---|---|---|---|---|---|---|---|
| alternate | graph_offset | 0.502508 | 0.379752 | 0.540549 | 0.454303 | 0.691387 | 0.446547 |
| alternate | blend_graph_offset | 0.490253 | 0.381144 | 0.530705 | 0.441196 | 0.660068 | 0.438152 |
| alternate | graph_huber | 0.500129 | 0.374118 | 0.542860 | 0.451045 | 0.689939 | 0.442683 |
| alternate | blend_graph_huber | 0.489484 | 0.379362 | 0.532241 | 0.439172 | 0.660823 | 0.435823 |
| alternate | graph_shallow | 0.506982 | 0.383014 | 0.541139 | 0.459130 | 0.696155 | 0.455471 |
| alternate | blend_graph_shallow | 0.492504 | 0.383022 | 0.531345 | 0.444583 | 0.661756 | 0.441814 |
| original | graph_feature | 0.505492 | 0.399752 | 0.547288 | 0.455217 | 0.659526 | 0.465677 |
| original | blend_graph_feature | 0.499560 | 0.393742 | 0.541315 | 0.447696 | 0.654764 | 0.460284 |
| original | graph_offset | 0.506104 | 0.378940 | 0.541652 | 0.464192 | 0.704115 | 0.441623 |
| original | blend_graph_offset | 0.492805 | 0.377257 | 0.531951 | 0.448561 | 0.665791 | 0.440466 |
| original | graph_calibrated | 0.555456 | 0.424848 | 0.599635 | 0.493613 | 0.787218 | 0.471966 |
| original | blend_graph_calibrated | 0.505174 | 0.388641 | 0.542929 | 0.454043 | 0.692074 | 0.448180 |
| original | label_shift | 0.576377 | 0.474636 | 0.639500 | 0.554972 | 0.734030 | 0.478746 |
| original | blend_label_shift | 0.516623 | 0.410912 | 0.566097 | 0.476974 | 0.672326 | 0.456806 |
| original | joint_shift | 0.571958 | 0.466668 | 0.625293 | 0.551046 | 0.728889 | 0.487894 |
| original | blend_joint_shift | 0.516615 | 0.411959 | 0.562148 | 0.477240 | 0.667931 | 0.463796 |
| original | graph_huber | 0.502253 | 0.379062 | 0.535098 | 0.459376 | 0.686181 | 0.451548 |
| original | blend_graph_huber | 0.492042 | 0.379132 | 0.529632 | 0.446419 | 0.658634 | 0.446392 |
| original | graph_shallow | 0.505918 | 0.380829 | 0.537951 | 0.457683 | 0.697250 | 0.455876 |
| original | blend_graph_shallow | 0.493352 | 0.379677 | 0.531212 | 0.444969 | 0.662558 | 0.448346 |
| original | previous_candidate | 0.497735 | 0.390774 | 0.540569 | 0.443899 | 0.653053 | 0.460378 |
| original | guarded_mae_pair | 0.490258 | 0.377257 | 0.531951 | 0.448561 | 0.653053 | 0.440466 |
| original | guarded_huber_pair | 0.490925 | 0.379132 | 0.529632 | 0.446419 | 0.653053 | 0.446392 |
| original | guarded_three_views | 0.490509 | 0.375910 | 0.530516 | 0.450766 | 0.653053 | 0.442302 |
| alternate | previous_candidate | 0.497722 | 0.398737 | 0.539876 | 0.439494 | 0.657469 | 0.453035 |
| alternate | guarded_mae_pair | 0.489733 | 0.381144 | 0.530705 | 0.441196 | 0.657469 | 0.438152 |
| alternate | guarded_huber_pair | 0.488813 | 0.379362 | 0.532241 | 0.439172 | 0.657469 | 0.435823 |
| alternate | guarded_three_views | 0.488943 | 0.376499 | 0.531697 | 0.442489 | 0.657469 | 0.436559 |

## 9. Проверки цели 0,48

Источник: [reports/round48/comparison.csv](xcelerate-metrix/reports/round48/comparison.csv). Строк: **44**.

| split | method | log_mae | Импульс | Шоколад плиточный | Снеки | Корма для животных | Напитки и энергетики |
|---|---|---|---|---|---|---|---|
| alternate | nonlinear_mae | 0.481079 | 0.379164 | 0.507420 | 0.432641 | 0.657469 | 0.428699 |
| alternate | replace_nonlinear_mae | 0.484824 | 0.385674 | 0.516780 | 0.431556 | 0.657469 | 0.432642 |
| alternate | diversify_nonlinear_mae | 0.485615 | 0.380956 | 0.522850 | 0.434517 | 0.657469 | 0.432281 |
| alternate | blend_nonlinear_mae | 0.481725 | 0.375828 | 0.514968 | 0.432976 | 0.657469 | 0.427386 |
| alternate | nonlinear_huber | 0.480053 | 0.381363 | 0.496980 | 0.433862 | 0.657469 | 0.430590 |
| alternate | replace_nonlinear_huber | 0.484325 | 0.386308 | 0.512872 | 0.432284 | 0.657469 | 0.432692 |
| alternate | diversify_nonlinear_huber | 0.485449 | 0.381342 | 0.520799 | 0.434762 | 0.657469 | 0.432874 |
| alternate | blend_nonlinear_huber | 0.481256 | 0.376672 | 0.510724 | 0.433222 | 0.657469 | 0.428192 |
| alternate | smooth_rich_graph | 0.495409 | 0.379314 | 0.542542 | 0.452372 | 0.657469 | 0.445348 |
| alternate | replace_smooth_rich_graph | 0.489206 | 0.380841 | 0.530968 | 0.439564 | 0.657469 | 0.437190 |
| alternate | diversify_smooth_rich_graph | 0.488751 | 0.380272 | 0.530249 | 0.439177 | 0.657469 | 0.436588 |
| alternate | blend_smooth_rich_graph | 0.489534 | 0.376337 | 0.532564 | 0.443794 | 0.657469 | 0.437508 |
| alternate | low_ridge_graph | 0.497883 | 0.383491 | 0.549464 | 0.458528 | 0.657469 | 0.440460 |
| alternate | replace_low_ridge_graph | 0.490962 | 0.383826 | 0.534122 | 0.443476 | 0.657469 | 0.435913 |
| alternate | diversify_low_ridge_graph | 0.490102 | 0.382169 | 0.532047 | 0.442131 | 0.657469 | 0.436695 |
| alternate | blend_low_ridge_graph | 0.491918 | 0.380160 | 0.536883 | 0.448514 | 0.657469 | 0.436565 |
| original | rich_graph | 0.500136 | 0.386202 | 0.549201 | 0.458778 | 0.653053 | 0.453444 |
| original | replace_rich_graph | 0.491243 | 0.379723 | 0.532598 | 0.444817 | 0.653053 | 0.446025 |
| original | diversify_rich_graph | 0.490153 | 0.377627 | 0.531575 | 0.445755 | 0.653053 | 0.442756 |
| original | blend_rich_graph | 0.491905 | 0.377359 | 0.535250 | 0.450848 | 0.653053 | 0.443017 |
| original | item_graph | 0.498204 | 0.382291 | 0.542052 | 0.455637 | 0.653053 | 0.457986 |
| original | replace_item_graph | 0.491638 | 0.379615 | 0.533136 | 0.443961 | 0.653053 | 0.448425 |
| original | diversify_item_graph | 0.490520 | 0.377873 | 0.532017 | 0.445406 | 0.653053 | 0.444252 |
| original | blend_item_graph | 0.491529 | 0.376834 | 0.532951 | 0.449175 | 0.653053 | 0.445632 |
| original | smooth_rich_graph | 0.496729 | 0.380721 | 0.534426 | 0.462209 | 0.653053 | 0.453235 |
| original | replace_smooth_rich_graph | 0.489964 | 0.377653 | 0.526087 | 0.447533 | 0.653053 | 0.445495 |
| original | diversify_smooth_rich_graph | 0.489544 | 0.376879 | 0.528203 | 0.447126 | 0.653053 | 0.442458 |
| original | blend_smooth_rich_graph | 0.490544 | 0.374909 | 0.528722 | 0.452655 | 0.653053 | 0.443380 |
| original | low_ridge_graph | 0.494863 | 0.375487 | 0.539080 | 0.460469 | 0.653053 | 0.446227 |
| original | replace_low_ridge_graph | 0.490147 | 0.376609 | 0.531730 | 0.446052 | 0.653053 | 0.443294 |
| original | diversify_low_ridge_graph | 0.489877 | 0.376524 | 0.531255 | 0.446844 | 0.653053 | 0.441707 |
| original | blend_low_ridge_graph | 0.490839 | 0.374380 | 0.532584 | 0.452726 | 0.653053 | 0.441454 |
| original | high_ridge_graph | 0.498693 | 0.389361 | 0.539634 | 0.464024 | 0.653053 | 0.447395 |
| original | replace_high_ridge_graph | 0.491835 | 0.382009 | 0.530869 | 0.449119 | 0.653053 | 0.444127 |
| original | diversify_high_ridge_graph | 0.490664 | 0.379138 | 0.530812 | 0.448239 | 0.653053 | 0.442076 |
| original | blend_high_ridge_graph | 0.492410 | 0.379824 | 0.532573 | 0.454407 | 0.653053 | 0.442192 |
| original | nonlinear_mae | 0.483252 | 0.385505 | 0.508658 | 0.439531 | 0.653053 | 0.429512 |
| original | replace_nonlinear_mae | 0.485437 | 0.384641 | 0.515855 | 0.435759 | 0.653053 | 0.437878 |
| original | diversify_nonlinear_mae | 0.486388 | 0.378523 | 0.522534 | 0.440592 | 0.653053 | 0.437236 |
| original | blend_nonlinear_mae | 0.482862 | 0.376471 | 0.514409 | 0.439618 | 0.653053 | 0.430759 |
| original | nonlinear_huber | 0.483707 | 0.386424 | 0.498439 | 0.444335 | 0.653053 | 0.436282 |
| original | replace_nonlinear_huber | 0.485981 | 0.385523 | 0.511952 | 0.439335 | 0.653053 | 0.440041 |
| original | diversify_nonlinear_huber | 0.486682 | 0.379118 | 0.520612 | 0.442079 | 0.653053 | 0.438550 |
| original | blend_nonlinear_huber | 0.483462 | 0.377324 | 0.510438 | 0.442545 | 0.653053 | 0.433953 |

## 10. Текущая ARIMA-поправка

Источник: [reports/arima/comparison.csv](xcelerate-metrix/reports/arima/comparison.csv). Строк: **2**.

| method | n_pairs | n_positive_actual | log_mae | error_factor | wape | within_30pct | prediction_to_actual | actual_total | predicted_total |
|---|---|---|---|---|---|---|---|---|---|
| nonlinear_transfer_ensemble | 2000 | 1946 | 0.482862 | 1.620706 | 0.501235 | 0.358171 | 0.769286 | 27630.500000 | 21255.749852 |
| catboost_arima_group | 2000 | 1946 | 0.484494 | 1.623353 | 0.502644 | 0.360226 | 0.746203 | 27630.500000 | 20617.959279 |

## 11. ARIMA по частям проверки

Источник: [reports/arima/fold_comparison.csv](xcelerate-metrix/reports/arima/fold_comparison.csv). Строк: **5**.

| fold | catboost_log_mae | arima_log_mae | difference |
|---|---|---|---|
| 0 | 0.492371 | 0.494860 | 0.002489 |
| 1 | 0.479267 | 0.477503 | -0.001764 |
| 2 | 0.469764 | 0.476643 | 0.006879 |
| 3 | 0.502925 | 0.503838 | 0.000913 |
| 4 | 0.470882 | 0.470362 | -0.000520 |

## 12. Категории с отложенными центрами

Источник: [reports/case_validation/categories_held_out_comparison.csv](xcelerate-metrix/reports/case_validation/categories_held_out_comparison.csv). Строк: **3**.

| n_categories | zero_support_fallbacks | n_pairs | n_positive_actual | log_mae | error_factor | wape | within_30pct | prediction_to_actual | actual_total | predicted_total |
|---|---|---|---|---|---|---|---|---|---|---|
| 3 | 7 | 2000 | 1946 | 0.558729 | 1.748449 | 0.555491 | 0.319116 | 0.764373 | 27630.500000 | 21120 |
| 4 | 7 | 2000 | 1946 | 0.569425 | 1.767251 | 0.558920 | 0.315519 | 0.785210 | 27630.500000 | 21695.750000 |
| 5 | 7 | 2000 | 1946 | 0.566997 | 1.762965 | 0.558803 | 0.320144 | 0.808002 | 27630.500000 | 22325.500000 |

## 13. Две предложенные замены: сравнение сценариев

Источник: [reports/pair_review/plan_comparison.csv](xcelerate-metrix/reports/pair_review/plan_comparison.csv). Строк: **9**.

| scenario | description | original_expected_utility_kzt | proposed_expected_utility_kzt | utility_change_kzt | original_expected_revenue_kzt | proposed_expected_revenue_kzt |
|---|---|---|---|---|---|---|
| base | Без снижения | 65293609.533900 | 65292809.615200 | -799.918790 | 65312134.328500 | 65310522.440000 |
| all_20 | Все объёмы −20% | 52218951.537800 | 52218837.179500 | -114.358202 | 52249707.462800 | 52248417.952000 |
| all_30 | Все объёмы −30% | 45677518.706300 | 45678092.627800 | 573.921448 | 45718494.029900 | 45717365.708000 |
| networks_20 | Только сети −20% | 54741229.380200 | 54752856.436000 | 11627.055877 | 54764950.683400 | 54775402.586700 |
| networks_30 | Только сети −30% | 49463838.260600 | 49482024.303200 | 18186.042566 | 49491358.860900 | 49507842.660100 |
| pets_20 | Только корма −20% | 57586254.239600 | 57606869.597600 | 20615.358014 | 57612552.684300 | 57631992.889800 |
| pets_30 | Только корма −30% | 53730477.475700 | 53762145.971500 | 31668.495772 | 53762761.862200 | 53792728.114600 |
| networks_pets_20 | Сети и корма −20% каждый | 48382796.266300 | 48412251.079800 | 29454.813589 | 48415521.431100 | 48442815.009600 |
| networks_pets_30 | Сети и корма −30% каждый | 40930579.580000 | 40972883.641100 | 42304.061162 | 40979829.276300 | 41018417.774100 |

## Исследовательские сценарии: полный индекс

| Сценарий | Описание из исходника |
|---|---|
| [build_historical_launches.py](xcelerate-metrix/experiments/build_historical_launches.py) | Назначение и параметры см. в исходном коде и отчёте соответствующей серии. |
| [check_calibration.py](xcelerate-metrix/experiments/check_calibration.py) | Nested outlet CV for a fixed, regularized SKU/size correction; no held labels in fitting. |
| [check_round48.py](xcelerate-metrix/experiments/check_round48.py) | Reproduce the selected nonlinear residual experiment against a frozen backbone. |
| [compare_domain_adaptation.py](xcelerate-metrix/experiments/compare_domain_adaptation.py) | Назначение и параметры см. в исходном коде и отчёте соответствующей серии. |
| [compare_history_features.py](xcelerate-metrix/experiments/compare_history_features.py) | Назначение и параметры см. в исходном коде и отчёте соответствующей серии. |
| [compare_kernel_neural.py](xcelerate-metrix/experiments/compare_kernel_neural.py) | Назначение и параметры см. в исходном коде и отчёте соответствующей серии. |
| [compare_model_families.py](xcelerate-metrix/experiments/compare_model_families.py) | Other model families, fixed grouped folds and settings, no outer early stopping. |
| [compare_pet_hurdle.py](xcelerate-metrix/experiments/compare_pet_hurdle.py) | Pet hurdle with train-only smoothed SKU zero priors and pooled positive quantiles. |
| [compare_pet_kernels.py](xcelerate-metrix/experiments/compare_pet_kernels.py) | Fixed robust multi-task kernel, no OOF prediction used as training feature. |
| [compare_pet_models.py](xcelerate-metrix/experiments/compare_pet_models.py) | Назначение и параметры см. в исходном коде и отчёте соответствующей серии. |
| [compare_pet_structure.py](xcelerate-metrix/experiments/compare_pet_structure.py) | Назначение и параметры см. в исходном коде и отчёте соответствующей серии. |
| [domain_research_inputs.py](xcelerate-metrix/experiments/domain_research_inputs.py) | Guard the frozen case-specific research against stale feature reuse. |
| [factor_view_features.py](xcelerate-metrix/experiments/factor_view_features.py) | Multiple history-only factor views; target SKU removed when encoding outlet. |
| [fit_domain_candidate.py](xcelerate-metrix/experiments/fit_domain_candidate.py) | Назначение и параметры см. в исходном коде и отчёте соответствующей серии. |
| [fit_history_candidate.py](xcelerate-metrix/experiments/fit_history_candidate.py) | Назначение и параметры см. в исходном коде и отчёте соответствующей серии. |
| [fit_pet_candidate.py](xcelerate-metrix/experiments/fit_pet_candidate.py) | Назначение и параметры см. в исходном коде и отчёте соответствующей серии. |
| [historical_item_graph.py](xcelerate-metrix/experiments/historical_item_graph.py) | Per-item robust masked historical regression, not a factorisation or future-label graph. |
| [history_refinement_features.py](xcelerate-metrix/experiments/history_refinement_features.py) | History-only features. Focal item's history excluded from each outlet profile. |
| [pet_launch_features.py](xcelerate-metrix/experiments/pet_launch_features.py) | Comparable product and observed repeat-order features, history only. |
| [pet_research_inputs.py](xcelerate-metrix/experiments/pet_research_inputs.py) | Prevent silent reuse of frozen research features on changed data. |

## Воспроизведение и границы интерпретации

Обычное обучение выбранного рецепта выполняется через `python run.py --stage all`. Старые исследовательские команды защищены отпечатками своих входов; их повторный запуск на новом состоянии может намеренно завершиться проверкой несоответствия. Дополнительные зависимости не принятых моделей перечислены в `experiments/requirements-model-zoo.txt`, линейной адаптации — в `experiments/requirements-domain-adaptation.txt`.

Сырые OOF-прогнозы, параметры, аудит частей, сравнения по SKU и условные bootstrap-интервалы находятся рядом с каждым CSV. Они позволяют проверить конкретную строку, но не превращают многократное сравнение на общей val в независимый скрытый тест. Никакая строка ниже не является результатом лидерборда.
