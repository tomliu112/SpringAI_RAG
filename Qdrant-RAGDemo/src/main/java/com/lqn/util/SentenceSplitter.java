package com.lqn.util;

import java.util.Arrays;
import java.util.List;
import java.util.stream.Collectors;

public class SentenceSplitter {

    public static List<String> split(String text) {

        return Arrays.stream(
                text.split("(?<=[。！？!?])")
            )
            .map(String::trim)
            .filter(s -> !s.isEmpty())
            .collect(Collectors.toList());
    }
}