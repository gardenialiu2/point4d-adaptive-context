"""Explicit old collector menus coexist with the new strict model schema."""
import numpy as np

from adaptive_point4d.scheduler import (
    CURRENT_FEATURES, LEGACY_FEATURES, choose_length, feature_matrix,
    load_model, train_payload,
)


def test_three_length_fit_roundtrip_keeps_output_menu_and_schema():
    rows=[]
    for index,value in enumerate((.1,.2,.8,.9)):
        rows.append({'candidate_lengths':[32,48,64], 'split':'train',
            'availability':'previous_accepted', 'sequence_id':str(index),
            'confidence_median':value, 'confidence_lower_quantile':value,
            'low_confidence_fraction':1-value, 'previous_chunks':[],
            'error_32':value, 'error_48':.5, 'error_64':1-value})
    saved=train_payload({'rows':rows},penalty=0,steps=2)['previous_accepted']
    assert saved['lengths']==[32,48,64]
    for raw in saved['models'].values():
        assert load_model(raw).predict(feature_matrix(rows,raw['history'])).shape==(4,3)
    assert choose_length(saved,rows[0],'linear')==32
    assert choose_length(saved,rows[-1],'linear')==64


def test_explicit_feature_names_take_precedence_over_legacy_menu():
    row={name:float(index+1) for index,name in enumerate(CURRENT_FEATURES)}
    row['candidate_lengths']=[32,48,64]
    # A saved strict model supplies its names explicitly. Menu compatibility
    # must not narrow that model's six measured features or history blocks.
    assert feature_matrix([row],True).shape==(1,13)
    actual=feature_matrix([row],True,CURRENT_FEATURES,require_measured=True)
    np.testing.assert_array_equal(actual[0,:6],np.arange(1,7))
    np.testing.assert_array_equal(actual[0,6:],np.zeros(16))
    assert actual.shape==(1,22)
    assert feature_matrix([row],False,LEGACY_FEATURES).shape==(1,3)
