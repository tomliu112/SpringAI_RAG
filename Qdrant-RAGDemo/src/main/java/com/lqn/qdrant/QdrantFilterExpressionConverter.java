package com.lqn.qdrant;

import io.qdrant.client.ConditionFactory;
import io.qdrant.client.grpc.Common.Condition;
import io.qdrant.client.grpc.Common.Filter;
import io.qdrant.client.grpc.Common.Range;
import java.util.ArrayList;
import java.util.List;
import org.springframework.ai.vectorstore.filter.Filter.Expression;
import org.springframework.ai.vectorstore.filter.Filter.ExpressionType;
import org.springframework.ai.vectorstore.filter.Filter.Group;
import org.springframework.ai.vectorstore.filter.Filter.Key;
import org.springframework.ai.vectorstore.filter.Filter.Operand;
import org.springframework.ai.vectorstore.filter.Filter.Value;

/**
 * Spring AI Filter Expression 转换为 Qdrant Filter
 * <p>
 * Qdrant Java Client: 1.19.0
 */
public class QdrantFilterExpressionConverter {

    public Filter convertExpression(Expression expression) {
        return convertOperand(expression);
    }

    protected Filter convertOperand(Operand operand) {

        Filter.Builder context = Filter.newBuilder();

        List<Condition> mustClauses = new ArrayList<>();
        List<Condition> shouldClauses = new ArrayList<>();
        List<Condition> mustNotClauses = new ArrayList<>();

        if (operand instanceof Group group) {
            return convertOperand(group.content());
        }

        if (operand instanceof Expression expression) {

            if (expression.type() == ExpressionType.NOT
                && expression.left() instanceof Group group) {

                mustNotClauses.add(
                    ConditionFactory.filter(
                        convertOperand(group.content())
                    )
                );
            } else if (expression.type() == ExpressionType.AND) {

                mustClauses.add(
                    ConditionFactory.filter(
                        convertOperand(expression.left())
                    )
                );

                mustClauses.add(
                    ConditionFactory.filter(
                        convertOperand(expression.right())
                    )
                );
            } else if (expression.type() == ExpressionType.OR) {

                shouldClauses.add(
                    ConditionFactory.filter(
                        convertOperand(expression.left())
                    )
                );

                shouldClauses.add(
                    ConditionFactory.filter(
                        convertOperand(expression.right())
                    )
                );
            } else {

                if (!(expression.right() instanceof Value value)) {
                    throw new IllegalArgumentException(
                        "Non AND/OR/NOT expression must have Value right argument!"
                    );
                }

                mustClauses.add(
                    parseComparison(
                        (Key) expression.left(),
                        value,
                        expression
                    )
                );
            }
        }

        return context
            .addAllMust(mustClauses)
            .addAllShould(shouldClauses)
            .addAllMustNot(mustNotClauses)
            .build();
    }

    protected Condition parseComparison(
        Key key,
        Value value,
        Expression exp) {

        ExpressionType type = exp.type();

        return switch (type) {

            case EQ -> buildEqCondition(key, value);

            case NE -> buildNeCondition(key, value);

            case GT -> buildGtCondition(key, value);

            case GTE -> buildGteCondition(key, value);

            case LT -> buildLtCondition(key, value);

            case LTE -> buildLteCondition(key, value);

            case IN -> buildInCondition(key, value);

            case NIN -> buildNInCondition(key, value);

            default -> throw new IllegalArgumentException(
                "Unsupported expression type: " + type
            );
        };
    }

    protected Condition buildEqCondition(Key key, Value value) {

        String identifier = doKey(key);

        if (value.value() instanceof String valueStr) {
            return ConditionFactory.matchKeyword(identifier, valueStr);
        }

        if (value.value() instanceof Number valueNum) {
            return ConditionFactory.match(
                identifier,
                Long.parseLong(valueNum.toString())
            );
        }

        throw new IllegalArgumentException(
            "Invalid value type for EQ. Only String or Number supported"
        );
    }

    protected Condition buildNeCondition(Key key, Value value) {

        String identifier = doKey(key);

        Condition condition;

        if (value.value() instanceof String valueStr) {

            condition = ConditionFactory.matchKeyword(
                identifier, valueStr
            );
        } else if (value.value() instanceof Number valueNum) {

            condition = ConditionFactory.match(
                identifier,
                Long.parseLong(valueNum.toString())
            );
        } else {

            throw new IllegalArgumentException(
                "Invalid value type for NE. Only String or Number supported"
            );
        }

        return ConditionFactory.filter(
            Filter.newBuilder()
                .addMustNot(condition)
                .build()
        );
    }

    protected Condition buildGtCondition(Key key, Value value) {

        String identifier = doKey(key);

        if (value.value() instanceof Number valueNum) {

            return ConditionFactory.range(
                identifier,
                Range.newBuilder()
                    .setGt(Double.parseDouble(valueNum.toString()))
                    .build()
            );
        }

        throw new IllegalArgumentException(
            "Unsupported value type for GT. Only Number supported"
        );
    }

    protected Condition buildLtCondition(Key key, Value value) {

        String identifier = doKey(key);

        if (value.value() instanceof Number valueNum) {

            return ConditionFactory.range(
                identifier,
                Range.newBuilder()
                    .setLt(Double.parseDouble(valueNum.toString()))
                    .build()
            );
        }

        throw new IllegalArgumentException(
            "Unsupported value type for LT. Only Number supported"
        );
    }

    protected Condition buildGteCondition(Key key, Value value) {

        String identifier = doKey(key);

        if (value.value() instanceof Number valueNum) {

            return ConditionFactory.range(
                identifier,
                Range.newBuilder()
                    .setGte(Double.parseDouble(valueNum.toString()))
                    .build()
            );
        }

        throw new IllegalArgumentException(
            "Unsupported value type for GTE. Only Number supported"
        );
    }

    protected Condition buildLteCondition(Key key, Value value) {

        String identifier = doKey(key);

        if (value.value() instanceof Number valueNum) {

            return ConditionFactory.range(
                identifier,
                Range.newBuilder()
                    .setLte(Double.parseDouble(valueNum.toString()))
                    .build()
            );
        }

        throw new IllegalArgumentException(
            "Unsupported value type for LTE. Only Number supported"
        );
    }

    protected Condition buildInCondition(Key key, Value value) {

        if (value.value() instanceof List<?> valueList
            && !valueList.isEmpty()) {

            Object firstValue = valueList.get(0);

            String identifier = doKey(key);

            if (firstValue instanceof String) {

                List<String> stringValues = new ArrayList<>();

                for (Object valueObj : valueList) {
                    if (!(valueObj instanceof String)) {
                        throw new IllegalArgumentException(
                            "IN values must have the same type"
                        );
                    }
                    stringValues.add((String) valueObj);
                }

                return ConditionFactory.matchKeywords(
                    identifier, stringValues
                );
            } else if (firstValue instanceof Number) {

                List<Long> longValues = new ArrayList<>();

                for (Object valueObj : valueList) {
                    if (!(valueObj instanceof Number)) {
                        throw new IllegalArgumentException(
                            "IN values must have the same type"
                        );
                    }

                    longValues.add(
                        Long.parseLong(valueObj.toString())
                    );
                }

                return ConditionFactory.matchValues(
                    identifier, longValues
                );
            }
        }

        throw new IllegalArgumentException(
            "IN only supports non-empty List of String or Number"
        );
    }

    protected Condition buildNInCondition(Key key, Value value) {

        if (value.value() instanceof List<?> valueList
            && !valueList.isEmpty()) {

            Object firstValue = valueList.get(0);

            String identifier = doKey(key);

            if (firstValue instanceof String) {

                List<String> stringValues = new ArrayList<>();

                for (Object valueObj : valueList) {
                    if (!(valueObj instanceof String)) {
                        throw new IllegalArgumentException(
                            "NIN values must have the same type"
                        );
                    }
                    stringValues.add((String) valueObj);
                }

                return ConditionFactory.matchExceptKeywords(
                    identifier, stringValues
                );
            } else if (firstValue instanceof Number) {

                List<Long> longValues = new ArrayList<>();

                for (Object valueObj : valueList) {
                    if (!(valueObj instanceof Number)) {
                        throw new IllegalArgumentException(
                            "NIN values must have the same type"
                        );
                    }

                    longValues.add(
                        Long.parseLong(valueObj.toString())
                    );
                }

                return ConditionFactory.matchExceptValues(
                    identifier, longValues
                );
            }
        }

        throw new IllegalArgumentException(
            "NIN only supports non-empty List of String or Number"
        );
    }

    protected String doKey(Key key) {

        String identifier = key.key();

        return hasOuterQuotes(identifier)
            ? removeOuterQuotes(identifier)
            : identifier;
    }

    protected boolean hasOuterQuotes(String str) {

        str = str.trim();

        return (str.startsWith("\"") && str.endsWith("\""))
            || (str.startsWith("'") && str.endsWith("'"));
    }

    protected String removeOuterQuotes(String in) {

        return in.substring(1, in.length() - 1);
    }
}
