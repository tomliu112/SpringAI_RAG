package com.lqn.util;

import com.huaban.analysis.jieba.JiebaSegmenter;
import java.util.stream.Collectors;

public class ChineseTokenizer {

    private final static JiebaSegmenter segmenter = new JiebaSegmenter();

    public static String tokenize(String text) {
        if (text == null || text.isBlank()) {
            return "";
        }
        return segmenter.process(
                text,
                JiebaSegmenter.SegMode.SEARCH
            ).stream()
            .map(token -> token.word)
            .collect(Collectors.joining(" "));
    }
}