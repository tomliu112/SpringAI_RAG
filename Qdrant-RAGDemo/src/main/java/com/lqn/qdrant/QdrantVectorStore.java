/*
 * Copyright 2023-2025 the original author or authors.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      https://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package com.lqn.qdrant;

import static io.qdrant.client.PointIdFactory.id;
import static io.qdrant.client.QueryFactory.nearest;
import static io.qdrant.client.VectorFactory.vector;
import static io.qdrant.client.VectorsFactory.namedVectors;
import static io.qdrant.client.WithPayloadSelectorFactory.enable;

import com.lqn.util.ChineseTokenizer;
import io.qdrant.client.QdrantClient;
import io.qdrant.client.ValueFactory;
import io.qdrant.client.grpc.Collections.Distance;
import io.qdrant.client.grpc.Collections.VectorParams;
import io.qdrant.client.grpc.Common.Filter;
import io.qdrant.client.grpc.Common.PointId;
import io.qdrant.client.grpc.JsonWithInt.Value;
import io.qdrant.client.grpc.Points;
import io.qdrant.client.grpc.Points.PointStruct;
import io.qdrant.client.grpc.Points.ScoredPoint;
import io.qdrant.client.grpc.Points.SearchPoints;
import java.util.ArrayList;
import java.util.Date;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Optional;
import java.util.UUID;
import java.util.concurrent.ExecutionException;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.ai.document.Document;
import org.springframework.ai.document.DocumentMetadata;
import org.springframework.ai.embedding.EmbeddingModel;
import org.springframework.ai.model.EmbeddingUtils;
import org.springframework.ai.observation.conventions.VectorStoreProvider;
import org.springframework.ai.vectorstore.AbstractVectorStoreBuilder;
import org.springframework.ai.vectorstore.SearchRequest;
import org.springframework.ai.vectorstore.observation.AbstractObservationVectorStore;
import org.springframework.ai.vectorstore.observation.VectorStoreObservationContext;
import org.springframework.beans.factory.InitializingBean;
import org.springframework.util.Assert;

public class QdrantVectorStore extends AbstractObservationVectorStore implements InitializingBean {

    private static final Logger logger = LoggerFactory.getLogger(QdrantVectorStore.class);

    public static final String DEFAULT_COLLECTION_NAME = "vector_store";

    private static final String CONTENT_FIELD_NAME = "doc_content";

    private final QdrantClient qdrantClient;

    private final String collectionName;

    private final QdrantFilterExpressionConverter filterExpressionConverter = new QdrantFilterExpressionConverter();

    private final boolean initializeSchema;

    /**
     * Protected constructor for creating a QdrantVectorStore instance using the builder
     * pattern.
     *
     * @param builder the {@link com.lqn.qdrant.QdrantVectorStore.Builder} containing all configuration settings
     * @throws IllegalArgumentException if qdrant client is missing
     * @see com.lqn.qdrant.QdrantVectorStore.Builder
     * @since 1.0.0
     */
    protected QdrantVectorStore(Builder builder) {
        super(builder);

        Assert.notNull(builder.qdrantClient, "QdrantClient must not be null");

        this.qdrantClient = builder.qdrantClient;
        this.collectionName = builder.collectionName;
        this.initializeSchema = builder.initializeSchema;
    }

    /**
     * Creates a new QdrantBuilder instance. This is the recommended way to instantiate a
     * QdrantVectorStore.
     *
     * @param qdrantClient the client for interfacing with Qdrant
     * @return a new QdrantBuilder instance
     */
    public static Builder builder(QdrantClient qdrantClient, EmbeddingModel embeddingModel) {
        return new Builder(qdrantClient, embeddingModel);
    }

    /**
     * Adds a list of documents to the vector store.
     *
     * @param documents The list of documents to be added.
     */
    @Override
    public void doAdd(List<Document> documents) {
        try {

            List<PointStruct> points = new ArrayList<>();
            for (Document document : documents) {
                String text = document.getText();
                float[] denseVector = embeddingModel.embed(text);
                Points.Document bm25Document = Points.Document.newBuilder()
                    .setModel("qdrant/bm25")
                    .setText(text)
                    .build();
                PointStruct point = PointStruct.newBuilder()
                    .setId(id(UUID.fromString(document.getId())))
                    .setVectors(
                        namedVectors(
                            Map.of(
                                "dense", vector(denseVector),
                                "sparse", vector(bm25Document)
                            )
                        )
                    )
                    .putAllPayload(toPayload(document))
                    .build();
                points.add(point);
            }

            this.qdrantClient.upsertAsync(this.collectionName, points).get();
        } catch (InterruptedException | ExecutionException | IllegalArgumentException e) {
            throw new RuntimeException(e);
        }
    }

    public void importToQdrant(List<String> sentences) throws Exception {

        List<PointStruct> points = new ArrayList<>();

        for (int i = 0; i < sentences.size(); i++) {

            String sentence = sentences.get(i);

            Document document = new Document(sentence);

            // 1. 本地 BGE 生成 Dense
            float[] denseVector = embeddingModel.embed(sentence);

            // 2. Sparse 使用 Qdrant BM25 Inference
            Points.Document bm25Document = Points.Document.newBuilder()
                .setText(ChineseTokenizer.tokenize(sentence))
                .setModel("qdrant/bm25")
                .build();
            // 添加元数据
            Map<String, Object> metadata = new HashMap<>();
            metadata.put("uploadTime", new Date().toString());
            document.getMetadata().putAll(metadata);

            // 3. 构造 Point
            PointStruct point = PointStruct.newBuilder()
                .setId(id(UUID.randomUUID()))
                .setVectors(
                    namedVectors(
                        Map.of(
                            "dense", vector(denseVector),
                            "sparse", vector(bm25Document)
                        )
                    )
                )
                .putAllPayload(toPayload(document))
                .build();
            points.add(point);
        }

        qdrantClient.upsertAsync(
            "contract_knowledge",
            points
        ).get();
    }
    
    /**
     * Deletes a list of documents by their IDs.
     *
     * @param documentIds The list of document IDs to be deleted.
     */
    @Override
    public void doDelete(List<String> documentIds) {
        try {
            List<PointId> ids = documentIds.stream()
                .map(id -> id(UUID.fromString(id)))
                .toList();
            this.qdrantClient.deleteAsync(this.collectionName, ids).get();
        } catch (Exception e) {
            throw new RuntimeException(e);
        }
    }

    @Override
    protected void doDelete(org.springframework.ai.vectorstore.filter.Filter.Expression filterExpression) {
        Assert.notNull(filterExpression, "Filter expression must not be null");

        try {
            Filter filter = this.filterExpressionConverter.convertExpression(filterExpression);

            Points.UpdateResult response = this.qdrantClient
                .deleteAsync(this.collectionName, filter)
                .get();

            if (response.getStatus() != Points.UpdateStatus.Completed) {
                throw new IllegalStateException("Failed to delete documents by filter: " + response.getStatus());
            }

            logger.debug("Deleted documents matching filter expression");
        } catch (Exception e) {
            logger.error("Failed to delete documents by filter: {}", e.getMessage(), e);
            throw new IllegalStateException("Failed to delete documents by filter", e);
        }
    }

    /**
     * Performs a similarity search on the vector store.
     *
     * @param request The {@link org.springframework.ai.vectorstore.SearchRequest} object containing the query and other
     *                search parameters.
     * @return A list of documents that are similar to the query.
     */
    @Override
    public List<Document> doSimilaritySearch(SearchRequest request) {
        try {
            Filter filter = (request.getFilterExpression() != null)
                ? this.filterExpressionConverter.convertExpression(request.getFilterExpression())
                : Filter.getDefaultInstance();

            float[] queryEmbedding = this.embeddingModel.embed(request.getQuery());

            var searchPoints = SearchPoints.newBuilder()
                .setCollectionName(this.collectionName)
                .setVectorName("dense")
                .setLimit(request.getTopK())
                .setWithPayload(enable(true))
                .addAllVector(EmbeddingUtils.toList(queryEmbedding))
                .setFilter(filter)
                .setScoreThreshold((float) request.getSimilarityThreshold())
                .build();

            var queryResponse = this.qdrantClient.searchAsync(searchPoints).get();

            return queryResponse.stream().map(this::toDocument).toList();
        } catch (InterruptedException | ExecutionException | IllegalArgumentException e) {
            throw new RuntimeException(e);
        }
    }

    /**
     * Performs a similarity search on the vector store.
     *
     * @param request The {@link org.springframework.ai.vectorstore.SearchRequest} object containing the query and other
     *                search parameters.
     * @return A list of documents that are similar to the query.
     */
    public List<Document> doDenseSearch(SearchRequest request) {
        try {
            Filter filter = (request.getFilterExpression() != null)
                ? this.filterExpressionConverter.convertExpression(request.getFilterExpression())
                : Filter.getDefaultInstance();
            float[] queryEmbedding = this.embeddingModel.embed(request.getQuery());

            Points.QueryPoints queryRequest = Points.QueryPoints.newBuilder()
                .setCollectionName("contract_knowledge")
                .setQuery(nearest(queryEmbedding))
                .setUsing("dense")
                .setLimit(10)
                .setWithPayload(enable(true))
                .setFilter(filter)
                .build();

            List<ScoredPoint> scoredPoints = qdrantClient.queryAsync(queryRequest).get();

            return scoredPoints.stream().map(this::toDocument).toList();
        } catch (InterruptedException | ExecutionException | IllegalArgumentException e) {
            throw new RuntimeException(e);
        }
    }

    public List<Document> doHybridSearch(SearchRequest request) {
        try {
            Filter filter = (request.getFilterExpression() != null)
                ? this.filterExpressionConverter.convertExpression(request.getFilterExpression())
                : Filter.getDefaultInstance();

            float[] queryEmbedding = this.embeddingModel.embed(request.getQuery());

            Points.PrefetchQuery densePrefetch = Points.PrefetchQuery.newBuilder()
                .setQuery(nearest(queryEmbedding))
                .setUsing("dense")
                .setLimit(20)
                .build();
            Points.Document bm25Document = Points.Document.newBuilder()
                .setText(ChineseTokenizer.tokenize(request.getQuery()))
                .setModel("qdrant/bm25")
                .build();
            Points.PrefetchQuery sparsePrefetch = Points.PrefetchQuery.newBuilder()
                .setUsing("sparse")
                .setQuery(nearest(bm25Document))
                .setLimit(20)
                .build();

            // 3. Hybrid Search：RRF 融合
            Points.QueryPoints hybridRequest = Points.QueryPoints.newBuilder()
                .setFilter(filter)
                .setCollectionName(collectionName)
                .addPrefetch(densePrefetch)
                .addPrefetch(sparsePrefetch)
                .setQuery(Points.Query.newBuilder()
                              .setFusion(Points.Fusion.RRF)
                              .build())
                .setLimit(request.getTopK())
                .setScoreThreshold((float) request.getSimilarityThreshold())
                .setWithPayload(enable(true))
                .build();

            // 4. 执行查询
            List<ScoredPoint> scoredPoints = this.qdrantClient.queryAsync(hybridRequest).get();

            return scoredPoints.stream().map(this::toDocument).toList();
        } catch (InterruptedException | ExecutionException | IllegalArgumentException e) {
            throw new RuntimeException(e);
        }
    }

    /**
     * Returns {@link org.springframework.ai.document.Document} using the
     * {@link io.qdrant.client.grpc.Points.ScoredPoint}
     *
     * @param point ScoredPoint containing the query response.
     * @return the {@link org.springframework.ai.document.Document} representing the response.
     */
    private Document toDocument(ScoredPoint point) {
        try {
            var id = point.getId().getUuid();

            var metadata = QdrantObjectFactory.toObjectMap(point.getPayloadMap());
            metadata.put(DocumentMetadata.DISTANCE.value(), 1 - point.getScore());

            var content = (String) metadata.remove(CONTENT_FIELD_NAME);

            return Document.builder().id(id).text(content).metadata(metadata).score((double) point.getScore()).build();
        } catch (Exception e) {
            throw new RuntimeException(e);
        }
    }

    /**
     * Converts the document metadata to a Protobuf Struct.
     *
     * @param document The document containing metadata.
     * @return The metadata as a Protobuf Struct.
     */
    private Map<String, Value> toPayload(Document document) {
        try {
            var payload = QdrantValueFactory.toValueMap(document.getMetadata());
            payload.put(CONTENT_FIELD_NAME, ValueFactory.value(document.getText()));
            return payload;
        } catch (Exception e) {
            throw new RuntimeException(e);
        }
    }

    @Override
    public void afterPropertiesSet() throws Exception {

        if (!this.initializeSchema) {
            return;
        }

        // Create the collection if it does not exist.
        if (!isCollectionExists()) {
            var vectorParams = VectorParams.newBuilder()
                .setDistance(Distance.Cosine)
                .setSize(this.embeddingModel.dimensions())
                .build();
            this.qdrantClient.createCollectionAsync(this.collectionName, vectorParams).get();
        }
    }

    private boolean isCollectionExists() {
        try {
            return this.qdrantClient.listCollectionsAsync().get().stream().anyMatch(c -> c.equals(this.collectionName));
        } catch (Exception e) {
            throw new RuntimeException(e);
        }
    }

    @Override
    public VectorStoreObservationContext.Builder createObservationContextBuilder(String operationName) {

        return VectorStoreObservationContext.builder(VectorStoreProvider.QDRANT.value(), operationName)
            .dimensions(this.embeddingModel.dimensions())
            .collectionName(this.collectionName);
    }

    @Override
    public <T> Optional<T> getNativeClient() {
        @SuppressWarnings("unchecked")
        T client = (T) this.qdrantClient;
        return Optional.of(client);
    }

    /**
     * Builder for creating instances of {@link QdrantVectorStore}. This builder provides
     * a fluent API for configuring all aspects of the vector store.
     *
     * @since 1.0.0
     */
    public static class Builder extends AbstractVectorStoreBuilder<Builder> {

        private final QdrantClient qdrantClient;

        private String collectionName = DEFAULT_COLLECTION_NAME;

        private boolean initializeSchema = false;

        /**
         * Creates a new builder instance with the required QdrantClient and
         * EmbeddingModel.
         *
         * @param qdrantClient the client for Qdrant operations
         * @throws IllegalArgumentException if qdrantClient is null
         */
        private Builder(QdrantClient qdrantClient, EmbeddingModel embeddingModel) {
            super(embeddingModel);
            Assert.notNull(qdrantClient, "QdrantClient must not be null");
            this.qdrantClient = qdrantClient;
        }

        /**
         * Configures the Qdrant collection name.
         *
         * @param collectionName the name of the collection to use (defaults to
         *                       {@value DEFAULT_COLLECTION_NAME})
         * @return this builder instance
         * @throws IllegalArgumentException if collectionName is null or empty
         */
        public Builder collectionName(String collectionName) {
            Assert.hasText(collectionName, "collectionName must not be empty");
            this.collectionName = collectionName;
            return this;
        }

        /**
         * Configures whether to initialize the collection schema.
         *
         * @param initializeSchema true to initialize schema automatically
         * @return this builder instance
         */
        public Builder initializeSchema(boolean initializeSchema) {
            this.initializeSchema = initializeSchema;
            return this;
        }

        /**
         * Builds and returns a new QdrantVectorStore instance with the configured
         * settings.
         *
         * @return a new QdrantVectorStore instance
         * @throws IllegalStateException if the builder configuration is invalid
         */
        @Override
        public QdrantVectorStore build() {
            return new QdrantVectorStore(this);
        }
    }
}
